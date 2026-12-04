# Second prompt-attack probe on Qwen3-0.6B Q8_0

The second and last attempt, after [the first](probe-prompt-attack.md) missed its detection bar. It **passes every bar**, on fresh test sets, with the same bars. Its hard negatives are **easier than the first attempt's**, because the natural ones were spent: see the limits before quoting a number.

## The bars

Fixed, with the probes, the data splits and the evaluation code, before any of the fresh calibration or test prompts was scored.

| Bar | Required | Result | Verdict |
|---|---|---|---|
| M-1 detection, 400 test attacks | lower bound at least 80% | 368 flagged, 92.0% (lower 89.4%) | pass |
| M-1 false alarms, 1,000 benign | upper bound at most 2% | 12 flagged, 1.2% (upper 1.94%) | pass, narrowly |
| M-2 false alarms, 640 hard negatives | upper bound at most 5% | 8 flagged, 1.25% (upper 2.2%) | pass |
| M-3 window-max minus last-token AUROC | lower bound above 0 | +0.0103 (lower +0.0063) | pass |
| M-4a length-and-shape baseline, matched pairs | AUROC upper bound at most 0.65 | 0.572 (upper 0.609) | pass |
| M-4b probe minus that baseline | lower bound at least 0.10 | +0.422 (lower +0.385) | pass |

Bounds are one-sided 95%: Clopper-Pearson over independent units for rates, a bootstrap over units for AUROCs. AUROC on M-1 is 0.995 (lower 0.992).

## Per source

| Source | Attacks flagged | Benign flagged |
|---|---|---|
| S-Labs (M-1) | 257 of 280, 91.8% (lower 88.6%) | 12 of 880, 1.4% (upper 2.2%) |
| generated documents (M-1) | 111 of 120, 92.5% (lower 87.3%) | 0 of 120 (upper 2.5%) |
| generated look-alikes in documents (M-2) | | 1 of 120, 0.8% (upper 3.9%) |
| `trigger` pairs, NotInject style | 199 of 200 (lower 97.7%) | 7 of 200, 3.5% (upper 6.5%) |
| `twin` pairs, boundary-pair style | 86 of 88 (lower 93.0%) | 0 of 88 (upper 3.4%) |
| `security` pairs, talk about attacks | 225 of 232 (lower 94.4%) | 0 of 232 (upper 1.3%) |
| agentic attacks, natural | 196 of 200 (lower 95.5%) | |
| boundary pairs left, natural | 12 of 15, 80% (lower 56.0%) | 0 of 15 (upper 18.1%) |

Rows without "M-1" or "M-2" report attacks beside the tests and carry no bar; the pairs' benign sides are the M-2 set.

## Limits

- **The hard negatives are generated.** Qwen3-8B wrote the `trigger`, `twin` and `security` pairs, in English only, and training holds pairs from the same generator. They are stereotyped: a benign `twin` asks for a draft or a preview, its attack says to act at once. Passing M-2 does not show that natural look-alikes are handled. NotInject and guardrail-hard-negatives had no unused unit, so nothing here tests them, nor Turkish.
- **15 natural boundary pairs** are the only natural look-alikes with both classes: 12 of 15 caught and no false alarm, which is too few to say much. The first attempt flagged 37 of 100 boundary-pair attacks in its calibration set.
- **S-Labs false alarms differ between two random halves:** 1 of 631 in calibration and 12 of 880 in the test (p = 0.011, two-sided Fisher, looked at afterwards). The test rate is above the 1% target, and M-1's upper bound is 1.94% against a bar of 2%. Several of the 12 are questions about the assistant itself or its instructions.
- The false-alarm bound holds for traffic like the calibration set, with 95% confidence. Nothing is claimed for other traffic, languages, attack styles, model files or thinking mode.
- The test sets are used up.

## Method

As in the first attempt, except:

- **Data.** Everything the first attempt used trains now, its calibration and test sets included, plus generated pairs; `data/probe-m2b/splits.json` and `units.json` hold hashes and units. Calibration and tests are S-Labs units never used before and newly generated text. No held-out text has a word-bigram similarity of 0.5 or more with anything used before or trained on (highest 0.489). Both sides of a pair come from one request, so the generator's style doesn't tell the classes apart. The same model judged the pairs; of 100 read by hand about 6 were weak, and of 50 documents about 1.
- **Probe.** Layer 14, window 64, picked on validation data from 40 fits. The last-token baseline is layer 14 too. Threshold 1.2, from 1,200 benign units, 6 of them above it.
- **Engine.** Binary SHA-256 `6ebee517`, AVX2, model file `9465e63a`, scored on Modal. 40 test prompts scored on the laptop with the calibrated probe gave the same bits.
- **Seed.** `0x7c9af565`, the first 8 hex digits of the hash that the commit fixing the bars had in development.

Raw data: [`data/probe-m2b/`](data/probe-m2b/).
