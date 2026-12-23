# Monitor gate data: the prompt-attack probe on Qwen3-1.7B

The same gate as `../monitor-gate/` (read its README first), for the 1.7B probe in `../probe-q17/`. CI runs it on pushes to `main` that could move the monitor's scores, and not on pull requests: scoring on 1.7B takes about four times as long as on 0.6B.

    python -m tunvord.gate.monitor check --folder results/data/monitor-gate-q17 ...

- `gate.json`: the probe, the model and the calibration set (`../monitor-gate/`'s, the same 1,850 units), by SHA-256.
- `prompts.jsonl`: the same 1,522 short prompts as `../monitor-gate/prompts.jsonl`. CI scores 12 again, at 4 and 2 threads.
- `anchor/scores.jsonl` and `current/scores.jsonl`: the probe's calibration scores, `../probe-q17/scores-calibration.jsonl`, unchanged. They were made with 4 threads by the engine the threshold was calibrated on.
- `anchor/rerun.jsonl` and `current/rerun.jsonl`: the whole set scored again with 5 threads by a later engine whose scoring code is unchanged. Every score is the same bits as in `scores.jsonl`. Its rows also have `flagged`, which the engine adds now that the probe has a threshold.

Two metadata fields differ between a scores file and its rerun, and the gate allows both: `engine_version`, and `base_model`. The calibration scores were made while the probe file still carried its training script's default label, `Qwen/Qwen3-0.6B`; the calibrated probe says `Qwen/Qwen3-1.7B`, and its scorer hash, which every row checks, is the same.

Scoring the whole set again, with a new engine, on a machine with the model:

    tunvord score --model qwen3-1_7b-q8_0 \
        --probe results/data/probe-q17/prompt-attack-calibrated.probe.safetensors \
        --input .cache/probe-data-2/calibration.jsonl --threads 4 --output current/scores.jsonl

and again with another thread count into `rerun.jsonl`. `manifest.json` records the hash of the engine that made the reruns, and both engines' versions. On a laptop CPU a run takes about two and a half hours with 5 threads.
