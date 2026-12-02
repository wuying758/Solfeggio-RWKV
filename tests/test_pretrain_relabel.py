"""Pretraining relabel contract: music, groups and condition dropout survive; labels follow the current scorer;
held-out near-duplicates of training melodies are removed."""
import json
from pathlib import Path
import tempfile
import unittest

from solfege.rules.score import STANDARD
from solfege.training.io import canonical, read
from solfege.training.pretrain.corpus import make_example
from solfege.training.pretrain.relabel import rebuild_pretrain
from solfege.training.pretrain.stream import CorpusStream

HEAD = 'X:1\nM:4/4\nL:1/8\nK:C\n'
TUNE_A = HEAD + 'C D E F G A G F | E D C D E G E C | D F A F D E F G | A B c B A G F E | D2 E2 F2 G2 | C8 |]\n'
# Shares A's first 16 notes (the first two bars), so only the leading windows coincide: partial overlap, not a copy.
TUNE_D = HEAD + 'C D E F G A G F | E D C D E G E C | G A B c d c B A | G F E D C D E F | G2 E2 C2 D2 | C8 |]\n'
TUNE_C = HEAD + 'G2 E2 C2 E2 | G2 c2 B2 G2 | A2 F2 D2 F2 | A2 d2 c2 A2 | G4 E4 | C8 |]\n'


def row(abc, sid, group, split, shift=0, drop=(), stale=None):
    example = make_example(abc, source='t', source_id=sid, group=group, split=split, shift=shift, drop_fields=drop)
    example['original_group'] = group
    if stale:  # simulate a release written by an older scorer: wrong P, old label version
        conditions = dict(example['conditions'], P=stale)
        prefix = '% cond:' + canonical(conditions) + '\n'
        example.update(conditions=conditions, prefix=prefix, training_abc=prefix + abc)
        example['label']['standard'] = 'dual-gradient-v0.2'
    return example


def write_release(root, rows_by_split):
    root.mkdir()
    counts = {}
    for split, rows in rows_by_split.items():
        with (root / f'{split}.jsonl').open('wb') as f:
            for r in rows:
                f.write((canonical(r) + '\n').encode())
        counts[f'{split}.jsonl'] = len(rows)
    (root / 'manifest.json').write_text(canonical(dict(
        format='deepear-abc-corpus-v2', release_id='old', context=1024,
        tokenizer=dict(format='abc-events-v1', vocab_size=295), counts=counts,
        files=[f'{s}.jsonl' for s in rows_by_split] + ['index.json'])))


class PretrainRelabelTests(unittest.TestCase):
    def build(self, near_duplicate=0.5):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        source = base / 'old'
        write_release(source, dict(
            train=[row(TUNE_A, 'a', 'g-a', 'train', drop=('B', 'Q'), stale=5),
                   row(TUNE_A, 'a', 'g-a', 'train', shift=2, drop=('R',))],
            validation=[row(TUNE_A, 'a-copy', 'g-copy', 'validation'), row(TUNE_D, 'd', 'g-d', 'validation'),
                        row(TUNE_C, 'c', 'g-c', 'validation')],
            test=[row(TUNE_C, 'c2', 'g-c2', 'test')]))
        return source, base / 'new', rebuild_pretrain(source, base / 'new', workers=1, near_duplicate=near_duplicate)

    def rows(self, root, split):
        return [json.loads(line) for line in (root / f'{split}.jsonl').read_text().splitlines()]

    def test_relabels_and_preserves_music_groups_and_dropout(self):
        source, out, report = self.build()
        old, new = self.rows(source, 'train'), self.rows(out, 'train')
        self.assertEqual([r['segment_id'] for r in old], [r['segment_id'] for r in new])
        for before, after in zip(old, new):
            self.assertEqual(before['training_abc'][len(before['prefix']):], after['training_abc'][len(after['prefix']):])
            self.assertEqual((before['group_id'], before['original_group']), (after['group_id'], after['original_group']))
            self.assertEqual([k for k, v in before['conditions'].items() if v == '*'],
                             [k for k, v in after['conditions'].items() if v == '*'])
            self.assertEqual(after['label']['standard'], STANDARD)
            self.assertEqual(after['prefix'], '% cond:' + canonical(after['conditions']) + '\n')
        self.assertEqual((old[0]['conditions']['P'], old[0]['label']['standard']), (5, 'dual-gradient-v0.2'))
        truth = make_example(TUNE_A, source='t', source_id='a', group='g-a', split='train', shift=0, drop_fields=('B', 'Q'))
        self.assertEqual(new[0]['conditions']['P'], truth['conditions']['P'])
        self.assertNotEqual(new[0]['conditions']['P'], 5)
        self.assertEqual(report['parent_condition_changes'], {'P': 1})
        self.assertTrue(report['music_preserved'] and not report['rejections'])

    def test_removes_only_heldout_near_duplicates(self):
        _, out, report = self.build()
        self.assertEqual([r['sample_id'] for r in self.rows(out, 'validation')], ['t:d', 't:c'])
        self.assertEqual([r['sample_id'] for r in self.rows(out, 'test')], ['t:c2'])
        held = read(out / 'held-near-duplicate.json')
        self.assertEqual([h['sample_id'] for h in held], ['t:a-copy'])
        self.assertEqual(held[0]['coverage'], 1.0)
        self.assertEqual(report['held_near_duplicate'], {'validation': 1})
        manifest = read(out / 'manifest.json')
        self.assertEqual((manifest['release_id'], manifest['standard']), ('new', STANDARD))
        self.assertEqual(manifest['counts'], {'train.jsonl': 2, 'validation.jsonl': 2, 'test.jsonl': 1})

    def test_lower_threshold_also_removes_partial_overlap(self):
        _, out, _ = self.build(near_duplicate=0.1)
        self.assertEqual([r['sample_id'] for r in self.rows(out, 'validation')], ['t:c'])
        coverage = {h['sample_id']: h['coverage'] for h in read(out / 'held-near-duplicate.json')}
        self.assertEqual(set(coverage), {'t:a-copy', 't:d'})
        self.assertTrue(0.1 <= coverage['t:d'] < 0.5)

    def test_loader_reads_output_and_refuses_unsafe_paths(self):
        source, out, _ = self.build()
        stream = CorpusStream(out, seed=0)
        stream.next_train()
        self.assertEqual(len(list(stream.validation_rows())), 2)
        with self.assertRaises(FileExistsError):
            rebuild_pretrain(source, out, workers=1)
        with self.assertRaises(ValueError):
            rebuild_pretrain(source, source / 'inside', workers=1)


if __name__ == '__main__':
    unittest.main()
