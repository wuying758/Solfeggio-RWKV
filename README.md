# Solfeggio-RWKV

**English** | [简体中文](README_CN.md)

Controllable monophonic sight-singing & ABC notation melody generation powered by **RWKV-7 (`x070`)**, featuring dual-gradient pitch/rhythm difficulty grading (`P1–P5 × R1–R5`, [standard-v0.4.1](source/solfege/rules/standard-v0.4.1.md)), modal tonality support (Chinese pentatonic `gong/shang/jue/zhi/yu` and church modes `dorian/phrygian/lydian/mixolydian`), custom BF16 CUDA training kernels, and CUDAGraph recurrent decoding.

## Project Structure

```text
Solfeggio-RWKV/
├── train.py / prepare.py              # Four-stage training & dataset preparation CLI
├── generate.py / evaluate.py          # Constrained ABC sampling & 61-request benchmark
├── evaluate_grid.py / rescore.py      # Multi-seed P×R difficulty grid eval & offline rescoring
├── review.py                          # Local web score/audio review UI
├── configs/                           # Training hyperparameters (512d & 768d stages)
├── docs/DATA_INVENTORY.md             # Corpus unification & v0.4.1 distribution inventory
├── source/solfege/
│   ├── notation/                      # ABC lexer/parser, tonality rules, 295-token event vocab
│   ├── rules/                         # Dual-gradient v0.4.1 scoring engine & standards
│   ├── backends/x070/                 # RWKV-7 model & custom BF16 CUDA kernels
│   ├── generation/                    # Explicit v2 condition contracts & CUDAGraph inference
│   ├── training/                      # pretrain / conditional / joint / tonal loops & streams
│   └── review/                        # Review server & static frontend
├── tools/                             # Corpus unification, rare-mode / R5 recovery, pretrain-v2 builder
└── tests/                             # Automated unit & integration tests
```

## Quick Start

```bash
git clone https://github.com/wuying758/Solfeggio-RWKV.git
cd Solfeggio-RWKV

conda create -n rwkv-abc python=3.11 -y
conda activate rwkv-abc
pip install -r requirements.txt
source env.sh

# Run unit tests (CPU-only)
CUDA_VISIBLE_DEVICES="" pytest tests -q
```

## Main Entrypoints & Workflows

| Entrypoint | Purpose |
| --- | --- |
| `tools/unify_corpus.py` | Deduplicate raw multi-source ABC pools by musical fingerprint and label under `v0.4.1` into `data/unified-v041/` (supports `--recover-dollar` and `--resume`) |
| `tools/ingest_rare_modes.py` | Recover equal-bar `chinese-folk-omr` pentatonic scores and `/2`-scaled `jrp`/`project_1520s` church-mode segments into `data/unified-v041/` |
| `tools/ingest_lossless_r5.py` | Extract lossless clean `4/8/16`-bar `R5` spans from non-clean parents into `data/unified-v041/` |
| `tools/build_pretrain_v2.py` | Plan (`--plan-only`), isolate holdouts (bidirectional 12-note near-duplicate check), and materialize 13-key augmented `data/pretrain-v2/` (supports `--resume`) |
| `train.py` | Run `pretrain`, `conditional`, `joint`, or `tonal` training with `--config`, `--data`, `--out`, `--source`, `--resume` |
| `generate.py` | Sample ABC scores from a checkpoint under explicit `(P, R, tonic, mode, B, M, Q)` constraints |
| `evaluate.py` / `evaluate_grid.py` | Run fixed 61-request or multi-seed P×R matrix evaluation benchmarks |
| `prepare.py` / `review.py` | Prepare downstream datasets (`continue`, `conditional`, `joint`, `tonal`, `r5-candidates`) and review audio/scores locally |

## Data & Training Notes

- **Large artifacts & external raw corpora stay outside Git**: `data/`, `models/`, `runs/`, and `.cache/` are ignored by [`.gitignore`](.gitignore). Note that `tools/unify_corpus.py`, `tools/ingest_rare_modes.py`, and `tools/ingest_lossless_r5.py` are corpus-building utilities that read raw upstream ABC/MusicXML pools (and external `xml2abc.py`) from the parent workspace (`../data/` and `../RWKV-7/data/`); raw third-party datasets are not bundled here.
- **Corpus unification (`data/unified-v041/`)**: `371,502` classified monophonic melodies (`+ 275,907` uncovered) spanning 26 sources under `dual-gradient-v0.4.1`; full breakdown in [`docs/DATA_INVENTORY.md`](docs/DATA_INVENTORY.md).
- **Pretrain v2 (`data/pretrain-v2/`)**: `2,785,847` key-augmented training examples across `222,935` unique clusters (~`1.48B` supervised tokens), `1,779` multi-style validation tunes, `585` test tunes, and `70` reserved modal/`R5` holdout groups (`368` rows) excluded from pretraining.
- **Training configs**: see [`configs/README.md`](configs/README.md) (`configs/pretrain-v2-w768.json` trains `12L × 768d` with `micro_batch=8, accumulation=2` and `40,000` updates).

## License

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE), [`LICENSES.md`](LICENSES.md), and [`source/solfege/backends/x070/LICENSE.upstream`](source/solfege/backends/x070/LICENSE.upstream).
