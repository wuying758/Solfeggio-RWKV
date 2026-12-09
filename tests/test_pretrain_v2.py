"""Unit tests for pretrain-v2 anti-leakage planning, clef transposition, and style weights."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

import build_pretrain_v2
from solfege.notation.parser import analyze_abc
from solfege.rules.score import label_score
from solfege.training.pretrain.corpus import canonical, make_example, transpose
from solfege.training.pretrain.stream import CorpusStream, source_weight
from unify_corpus import _process_item


TUNE_1 = "M:4/4\nL:1/8\nK:C\nC D E F G A G F | E D C D E G E C | D F A F D E F G | A B c B A G F E |\n"
TUNE_2 = "M:4/4\nL:1/8\nK:C\nG2 E2 C2 E2 | G2 c2 B2 G2 | A2 F2 D2 F2 | G2 E2 C4 |]\n"
# Tune 2 repeated verbatim after 4 unrelated bars: candidate coverage is 0.5, heldout coverage is 1.0.
TUNE_2_EXT = (
    "M:4/4\nL:1/8\nK:C\n"
    "C2 D2 E2 F2 | G2 A2 B2 c2 | c2 B2 A2 G2 | F2 E2 D2 C2 | "
    "G2 E2 C2 E2 | G2 c2 B2 G2 | A2 F2 D2 F2 | G2 E2 C4 |]\n"
)
TUNE_CN = "M:2/4\nL:1/8\nK:C\nC D E G | A G E D | E G A c | A G E2 |]\n"
TUNE_R5 = "M:4/4\nL:1/16\nK:C\n(3CCC C C (3CCC C C C8 | C2 D2 E2 F2 G4 E4 | D2 E2 F2 G2 A4 G4 | C16 |]\n"


class PretrainV2Tests(unittest.TestCase):
    def test_transpose_preserves_display_clefs_and_source_weights(self):
        bass_abc = "M:4/4\nL:1/8\nK:bass\nC, D, E, F, G,4 | E, D, C,2 C,4 |]\n"
        shifted = transpose(bass_abc, 2)
        self.assertIn("K:D bass", shifted)
        parsed = analyze_abc(shifted)
        self.assertEqual(parsed["melody"]["key"], "D")
        orig_p = [n["pitch"] for n in analyze_abc(bass_abc)["notation_notes"] if n["pitch"] is not None]
        new_p = [n["pitch"] for n in parsed["notation_notes"] if n["pitch"] is not None]
        self.assertEqual(new_p, [p + 2 for p in orig_p])
        ex = make_example(shifted, source="jrp", source_id="b1", group="jrp:g1", split="train", shift=2)
        self.assertEqual(ex["conditions"]["tonic"], "D")

        self.assertEqual(source_weight("bach370"), 8)
        self.assertEqual(source_weight("chinese_folk_omr"), 4)
        self.assertEqual(source_weight("humdrum_full"), 2)
        self.assertEqual(source_weight("irishman_train"), 1)

    def test_reserved_holdouts_balance_validation_and_test_within_each_bucket(self):
        records = []
        for idx in range(8):
            mode = ("dorian", "phrygian")[idx % 2]
            records.append(
                dict(
                    group=f"g-jrp-{idx}",
                    split="candidate",
                    raw_pool="rare_mode_jrp",
                    raw_holds=False,
                    raw_compat=True,
                    raw_compat_modes=[f"{mode}:D"],
                    raw_rhythm=2,
                    raw_pitch=2,
                )
            )
        reserved, counts = build_pretrain_v2._select_reserved_holdouts(
            records, chinese_target=0, church_target=8, r5_target=0
        )
        self.assertEqual(len(reserved), 8)
        self.assertEqual(counts["church_jrp/dorian/validation"], 2)
        self.assertEqual(counts["church_jrp/dorian/test"], 2)
        self.assertEqual(counts["church_jrp/phrygian/validation"], 2)
        self.assertEqual(counts["church_jrp/phrygian/test"], 2)

    def test_plan_and_build_isolate_holdouts_and_reverse_near_duplicates(self):
        rows = [
            _process_item(("pretrain_v1", "essen", "v1", "g-val", "validation", True, TUNE_2, None))[3],
            _process_item(("pretrain_v1", "essen", "t1", "g-test", "test", True, TUNE_1, None))[3],
            # Candidate near-duplicate containing validation TUNE_2 inside an 8-bar tune -> must drop.
            _process_item(("handoff_full", "pdmx", "dup1", "g-dup", "candidate", True, TUNE_2_EXT, None))[3],
            # Distinct clean train candidate -> must survive.
            _process_item(("handoff_full", "bach370", "ok1", "g-ok", "candidate", True, "M:4/4\nL:1/8\nK:G\nG A B c d2 B2 | c A F D G4 | B d c B A2 G2 | F A G F G4 |]\n", None))[3],
            # Chinese OMR holdout candidate (1 requested) and clean R5 holdout candidate (1 requested).
            _process_item(("rare_mode_omr", "chinese_folk_omr", "cn1", "g-cn1", "candidate", True, TUNE_CN, None))[3],
            _process_item(("lossless_r5", "pdmx", "r5_1", "g-r5_1", "candidate", True, TUNE_R5, None))[3],
        ]
        self.assertTrue(all(isinstance(r, dict) and r["label"]["status"] == "classified" for r in rows))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "classified.jsonl"
            labels.write_text("".join(canonical(r) + "\n" for r in rows), encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                plan = build_pretrain_v2.build_plan(
                    labels,
                    workers=1,
                    near_duplicate=0.5,
                    chinese_holdout=1,
                    church_holdout=0,
                    r5_holdout=1,
                )

            self.assertEqual(len(plan["reserved_holdouts"]), 2)
            self.assertEqual(plan["summary"]["near_duplicate_dropped"], 1)
            train_groups = {p["group"] for p in plan["parents"] if p["split"] == "train"}
            reserved_groups = {r["group"] for r in plan["reserved_holdouts"]}
            self.assertEqual(train_groups, {"g-ok"})
            self.assertEqual(reserved_groups, {"g-cn1", "g-r5_1"})

            out = root / "pretrain-v2"
            with contextlib.redirect_stdout(io.StringIO()):
                report = build_pretrain_v2.build_from_plan(plan, out, shifts=(-1, 0, 1), workers=1)

            self.assertEqual(report["counts"], {"train": 3, "validation": 1, "test": 1})
            stream = CorpusStream(out, seed=0)
            _, sample = stream.next_train()
            self.assertEqual(sample["group_id"], "cluster:bach370:ok1")
            self.assertEqual(len(list(stream.validation_rows())), 1)
            self.assertEqual(len(json.loads((out / "heldout-modal-r5.json").read_text())), 2)

    def test_validation_expansion_promotes_clusters_cleanly_without_leakage(self):
        # 5 distinct candidate tunes: one shares cluster/near-dup with promoted tune; phrygian must stay in train.
        cands = [
            ("pdmx", "p1", "g-p1", "M:4/4\nL:1/8\nK:C\nC D E F G A B c | c B A G F E D C | E G c G E G E C | D F A F G4 |]\n"),
            ("pdmx", "p2", "g-p2", "M:4/4\nL:1/8\nK:G\nG A B c d2 B2 | d c B A G2 D2 | E G c A F D E F | G2 B2 G4 |]\n"),
            ("pdmx", "p3", "g-p3", "M:3/4\nL:1/8\nK:F\nF2 A2 c2 | d2 c2 A2 | G2 B2 A2 | G4 F2 |]\n"),
            ("pdmx", "p4", "g-p4", "M:4/4\nL:1/8\nK:D\nD F A d c B A G | F E D E F G A2 | B G E G A F D F | E2 D2 D4 |]\n"),
            ("pdmx", "ph1", "g-ph1", "M:4/4\nL:1/8\nK:Ephr\nE F G A B c d e | d c B A G F E2 | F E D E G F E D | E4 E4 |]\n"),
        ]
        # Candidate duplicate of p1 with 4 extra prefix bars so window overlap >= 0.5 catches whichever isn't promoted.
        dup_of_p1 = (
            "pdmx",
            "p1dup",
            "g-p1dup",
            "M:4/4\nL:1/8\nK:C\n"
            "C2 E2 G2 E2 | D2 F2 A2 F2 | E2 G2 c2 G2 | G2 F2 E2 D2 | "
            "C D E F G A B c | c B A G F E D C | E G c G E G E C | D F A F G4 |]\n",
        )
        rows = [
            _process_item(("pretrain_v1", "essen", "v0", "g-val0", "validation", True, TUNE_2, None))[3],
            _process_item(("pretrain_v1", "essen", "t0", "g-test0", "test", True, TUNE_1, None))[3],
        ]
        for src, sid, gid, abc in cands + [dup_of_p1]:
            rec = _process_item(("handoff_full", src, sid, gid, "candidate", True, abc, None))[3]
            self.assertEqual(rec["label"]["status"], "classified")
            rows.append(rec)

        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "classified.jsonl"
            labels.write_text("".join(canonical(r) + "\n" for r in rows), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                plan = build_pretrain_v2.build_plan(
                    labels,
                    workers=1,
                    near_duplicate=0.5,
                    chinese_holdout=0,
                    church_holdout=0,
                    r5_holdout=0,
                    r5_validation_target=0,
                    validation_quotas={"pdmx": 1},
                    seed=1,
                )
            self.assertEqual(plan["summary"]["validation_expansion"]["promoted_clusters"], 1)
            val_clusters = {p["cluster_id"] for p in plan["parents"] if p["split"] == "validation"}
            train_clusters = {p["cluster_id"] for p in plan["parents"] if p["split"] == "train"}
            self.assertEqual(len(val_clusters), 2)
            self.assertFalse(val_clusters & train_clusters)
            # Phrygian must remain in train, never promoted to validation.
            self.assertTrue(any(p["source_id"] == "ph1" and p["split"] == "train" for p in plan["parents"]))
            # If p1 was promoted into validation, p1dup must be dropped as near-duplicate (and vice versa).
            if any(p["source_id"] == "p1" and p["split"] == "validation" for p in plan["parents"]):
                self.assertFalse(any(p["source_id"] == "p1dup" and p["split"] == "train" for p in plan["parents"]))

    def test_build_from_plan_resume_with_checkpoint_and_legacy_crash(self):
        rows = [
            _process_item(("pretrain_v1", "essen", "v0", "g-val0", "validation", True, TUNE_2, None))[3],
            _process_item(("pretrain_v1", "essen", "t0", "g-test0", "test", True, TUNE_1, None))[3],
            _process_item(("handoff_full", "bach370", "m1", "g-m1", "candidate", True, "M:4/4\nL:1/8\nK:G\nG A B c d2 B2 | c A F D G4 | B d c B A2 G2 | F A G F G4 |]\n", None))[3],
            _process_item(("handoff_full", "pdmx", "m2", "g-m2", "candidate", True, "M:3/4\nL:1/8\nK:F\nF2 A2 c2 | d2 c2 A2 | G2 B2 A2 | G4 F2 |]\n", None))[3],
            _process_item(("handoff_full", "pdmx", "m3", "g-m3", "candidate", True, "M:4/4\nL:1/8\nK:D\nD F A d c B A G | F E D E F G A2 | B G E G A F D F | E2 D2 D4 |]\n", None))[3],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "classified.jsonl"
            labels.write_text("".join(canonical(r) + "\n" for r in rows), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                plan = build_pretrain_v2.build_plan(
                    labels,
                    workers=1,
                    near_duplicate=0.5,
                    chinese_holdout=0,
                    church_holdout=0,
                    r5_holdout=0,
                    r5_validation_target=0,
                    validation_quotas={},
                )

            ref_dir = root / "ref"
            with contextlib.redirect_stdout(io.StringIO()):
                ref_report = build_pretrain_v2.build_from_plan(plan, ref_dir, shifts=(-1, 0, 1), workers=1)

            # 1. Checkpoint resume: simulate crash right after checkpoint_every=3 with torn bytes appended.
            ckpt_dir = root / "ckpt"
            orig_augment = build_pretrain_v2._augment
            calls = 0

            def interrupting_augment(job):
                nonlocal calls
                calls += 1
                if calls == 5:
                    raise RuntimeError("simulated mid-build crash")
                return orig_augment(job)

            old_fn = build_pretrain_v2._augment
            build_pretrain_v2._augment = interrupting_augment
            try:
                with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
                    build_pretrain_v2.build_from_plan(
                        plan, ckpt_dir, shifts=(-1, 0, 1), workers=1, checkpoint_every=3
                    )
            finally:
                build_pretrain_v2._augment = old_fn

            self.assertTrue((ckpt_dir / "build-state.json").is_file())
            # Append torn incomplete JSON to simulate mid-write crash after checkpoint.
            with (ckpt_dir / "train.jsonl").open("ab") as f:
                f.write(b'{"truncated": ')
            with (ckpt_dir / "index.partial.jsonl").open("ab") as f:
                f.write(b'{"partial_idx": ')

            with contextlib.redirect_stdout(io.StringIO()):
                ckpt_report = build_pretrain_v2.build_from_plan(
                    plan, ckpt_dir, shifts=(-1, 0, 1), workers=1, resume=True, checkpoint_every=2
                )
            self.assertTrue(ckpt_report["resumed"])
            self.assertFalse(ckpt_report["recovered_without_checkpoint"])
            self.assertEqual(ckpt_report["counts"], ref_report["counts"])
            self.assertEqual(ckpt_report["rejections"], ref_report["rejections"])
            self.assertFalse((ckpt_dir / "build-state.json").exists())
            self.assertFalse((ckpt_dir / "index.partial.jsonl").exists())
            for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "index.json", "manifest.json"):
                if fname == "manifest.json":
                    ref_m = json.loads((ref_dir / fname).read_text())
                    got_m = json.loads((ckpt_dir / fname).read_text())
                    ref_m.pop("release_id")
                    got_m.pop("release_id")
                    self.assertEqual(got_m, ref_m)
                else:
                    self.assertEqual((ckpt_dir / fname).read_bytes(), (ref_dir / fname).read_bytes())

            # 2. Legacy crash recovery (no build-state.json, partial parent rows + torn EOF line).
            legacy_dir = root / "legacy"
            legacy_dir.mkdir()
            for fname in ("held-cross-split.json", "held-near-duplicate.json", "heldout-modal-r5.json", "plan-summary.json"):
                (legacy_dir / fname).write_bytes((ref_dir / fname).read_bytes())
            # Keep val/test complete rows plus first 4 train rows (1 complete parent + 1/3 of second train parent) + torn line.
            (legacy_dir / "validation.jsonl").write_bytes((ref_dir / "validation.jsonl").read_bytes())
            (legacy_dir / "test.jsonl").write_bytes((ref_dir / "test.jsonl").read_bytes())
            train_lines = (ref_dir / "train.jsonl").read_bytes().splitlines(keepends=True)
            (legacy_dir / "train.jsonl").write_bytes(b"".join(train_lines[:4]) + b'{"half_written":true')

            with contextlib.redirect_stdout(io.StringIO()):
                leg_report = build_pretrain_v2.build_from_plan(
                    plan, legacy_dir, shifts=(-1, 0, 1), workers=1, resume=True
                )
            self.assertTrue(leg_report["resumed"])
            self.assertTrue(leg_report["recovered_without_checkpoint"])
            self.assertEqual(leg_report["counts"], ref_report["counts"])
            for fname in ("train.jsonl", "validation.jsonl", "test.jsonl", "index.json"):
                self.assertEqual((legacy_dir / fname).read_bytes(), (ref_dir / fname).read_bytes())
            stream = CorpusStream(legacy_dir, seed=0)
            self.assertEqual(len(list(stream.validation_rows())), 1)


if __name__ == "__main__":
    unittest.main()
