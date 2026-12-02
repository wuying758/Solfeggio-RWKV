"""Read and index joint-condition examples."""
from dataclasses import asdict
from solfege.training.io import read, safe_relative
from solfege.generation.conditions import validate_example

FORMAT = "rwkv-joint-condition-release-v1"

def _index_entry(ref, row):
    c = row["example"]["conditions"]
    return dict(
        ref=asdict(ref),
        **{k: row[k] for k in ("pool", "role", "prior_exposure")},
        **{k: c[k] for k in ("task", "tonic", "mode", "P", "R")},
    )


def verify_release(root):
    manifest = read(root / "manifest.json")
    if manifest["format"] != FORMAT:
        raise ValueError("expected a joint-condition dataset")
    for name in ("index.json", "examples.jsonl"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    return manifest


def _read_bound(root, ref, entry):
    import json
    with safe_relative(root, ref.relative_path).open("rb") as f:
        f.seek(ref.byte_offset)
        row = json.loads(f.read(ref.byte_length))
    example = row["example"]
    validate_example(example)
    if any(row[k] != getattr(ref, k) for k in ("segment_id", "sample_id", "group_id", "split")):
        raise ValueError("row/index identity mismatch")
    return ref, example
