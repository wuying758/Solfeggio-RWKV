# Licenses & Attribution

- **Project Code**: Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
- **RWKV-7 (`x070`) Architecture & CUDA Kernels**: Originated from [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM) under the Apache License 2.0 (see [`source/solfege/backends/x070/LICENSE.upstream`](source/solfege/backends/x070/LICENSE.upstream)).
- **Local Modifications**: Masked music cross-entropy training objective, lossless ABC event tokenizer & parser, `dual-gradient-v0.4.1` difficulty rubric, conditional & modal generation contracts, CUDAGraph recurrent inference, corpus unification/deduplication pipeline, and review/evaluation tooling.
- **External Corpora**: Raw third-party music corpora (ABC / MusicXML / MIDI collections) are not redistributed in this repository and remain subject to their respective upstream dataset licenses.
