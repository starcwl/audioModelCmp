# KE-SemanticVAD (text only)

The [official checkpoint](https://huggingface.co/KE-Team/KE-SemanticVAD) is given text rather than waveforms. When a human is speaking it predicts complete/unfinished; when an agent is speaking it predicts interruption/backchannel. The assistant-speaking condition is known to the benchmark, not inferred by the model.

The [official test release](https://huggingface.co/datasets/KE-Team/SemanticVAD-Dataset) has 4,400 rows. Labels disagree between the row and the terminal annotation on 516 rows, excluded by the benchmark; the test uses 16 deterministic rows per language and category from those remaining. This is an author-data slice, not a held-out third-party benchmark or a reimplementation of their published aggregate. The curated Mandarin group instead uses distinct source transcript prefixes and actual final texts from this project's fixtures (no ASR). A complete clause followed by a continuation counts as hold in that group by design.

`report.md` aggregates confusion and scoring by condition. `predictions.jsonl` records the input transcript, source row/fixture ID, ground truth, model output and timing. Do not compare these scores directly to audio-only model scores, or add generation time to endpoint delay without first measuring ASR and transport.
