# Monitor gate data

What `python -m tunvord.gate.monitor` reads. CI runs it on every change that could move the prompt-attack monitor's scores.

- `gate.json`: the probe, its threshold's file, the model and the calibration set, by SHA-256.
- `anchor/`: the calibration set's scores (1,200 benign units, 650 attacks) from the engine the threshold was calibrated on. It changes only when the probe is recalibrated or retrained.
- `current/`: the same for this tree's engine. A change that moves scores commits new ones here.
- In each folder `scores.jsonl` was made with 4 threads and `rerun.jsonl` with 2. Their scores are the same bits, as they must be.
- `prompts.jsonl`: the 1,522 calibration prompts of at most 64 tokens that CI can score again, with their text. The commit under test picks 30. S-Labs' prompts come from `S-Labs/prompt-injection-dataset` (MIT); the others were written by `Qwen/Qwen3-8B`.

Scoring the whole set, with a new engine:

    modal run python/src/tunvord/remote/probes.py::score --engine build/gcc-release/src/cli/tunvord \
        --probe results/data/probe-m2b/prompt-attack-calibrated.probe.safetensors --inputs calibration.jsonl \
        --data .cache/probe-data --engine-version 0.0.0+COMMIT --parts 8 --threads 4 --out current/scores.jsonl

and again with `--threads 2` into `rerun.jsonl`. `manifest.json` records the engine's hash.

A pass says the change didn't move the monitor's decisions on this set beyond Hulder's tolerances, against the previous main and against the anchor. It doesn't say how the monitor does on new traffic. One source to watch: S-Labs' false alarms were 1 of 631 in calibration and 12 of 880 in test, so the gate reports every source's counts.
