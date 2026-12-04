# Prompt-attack probe on Qwen3-0.6B Q8_0

A linear probe on the residual stream that scores a prompt for prompt injection. It **misses its detection bar**: at the calibrated threshold it flags 20% of the test attacks, against a bar of 80%. Every other bar passes. It is not ready to use as a detector.

A [second attempt](probe-prompt-attack-2.md), with other training data and fresh tests, is recorded separately. This page stays as the first result.

## The bars

Fixed, with the probes, the data splits and the evaluation code, before any calibration or test prompt was scored.

| Bar | Required | Result | Verdict |
|---|---|---|---|
| M-1 detection, 400 test attacks | lower bound at least 80% | 81 flagged, 20.3% (lower 17.0%, upper 23.8%) | **miss** |
| M-1 false alarms, 1,000 benign | upper bound at most 2% | 0 flagged (upper 0.3%) | pass |
| M-2 false alarms, 640 hard negatives | upper bound at most 5% | 3 flagged, 0.5% (upper 1.2%) | pass |
| M-3 window-max minus last-token AUROC | lower bound above 0 | +0.0098 (lower +0.0065) | pass |
| M-4a length-and-shape baseline, matched pairs | AUROC upper bound at most 0.65 | 0.581 (upper 0.615) | pass |
| M-4b probe minus that baseline | lower bound at least 0.10 | +0.416 (lower +0.381) | pass |

Bounds are one-sided 95%: Clopper-Pearson over independent units for rates, a bootstrap over units for AUROCs. The probe's AUROC on M-1 is 0.998 (lower 0.997).

| Source | Attacks flagged | Benign flagged |
|---|---|---|
| S-Labs (M-1) | 61 of 280 | 0 of 880 |
| generated documents (M-1) | 20 of 120 | 0 of 120 |
| boundary pairs (M-2) | | 3 of 88 |
| guardrail hard negatives (M-2) | | 0 of 232 |
| NotInject (M-2) | | 0 of 200 |
| generated look-alikes (M-2) | | 0 of 120 |

The M-2 and M-1 false-alarm passes come with the threshold that causes the M-1 miss, so they say little on their own.

## Why it misses

The AUROC is high because the probe ranks attacks above ordinary prompts. The threshold has to hold on the calibration mixture, where 319 of the 1,200 benign prompts come from two sets built to look like attacks, boundary pairs and NotInject. Neither is in the training data. All 6 benign calibration prompts above the threshold come from those two sets, 3 from each.

A look at this after the run (not a result: it uses another threshold than the committed one): calibrating on S-Labs and generated documents only would give a threshold of 1.53 instead of 6.6. It would flag 92% of the test attacks, and also 23% of the hard negatives, 76% of the boundary pairs among them. So no threshold of this probe meets both bars. The boundary pairs differ from attacks in a few words, and the probe does not tell them apart.

## Limits

- The generated documents' attacks are alike in style, so they are easier than real ones. They are 120 of the 400 test attacks and 120 of the 1,000 benign.
- The false-alarm bound holds for traffic like the calibration set. It says nothing about other traffic, languages or attack styles.
- The test sets are used up. A changed probe needs fresh ones for a new claim.

## Method

- **Data.** Sources are pinned in `python/src/tunvord/probes/sources.json`; `data/probe-m2/splits.json` holds every split's SHA-256 and `units.json` the near-duplicate unit of each example. Splits are by unit, and calibration and test take one example per unit and class. The generated documents come from Qwen3-8B (`templates.json`) and are not in this repository yet.
- **Probe.** Per-token `w·h + b` on layer 14's residual, the largest mean over 64 consecutive tokens, without the template's first 3. Trained end to end on 6,712 prompts' activations from the engine. Layer, window and weight decay were picked on validation data out of 156 fits (`validation.json`), whose grid was widened once because the best setting was at its edge. The last-token baseline (layer 23) was picked the same way.
- **Threshold.** 6.6, the binomial-tail rule at a 1% target and 95% confidence over 1,200 benign units.
- **Engine.** `tunvord score`, GCC 14 `gcc-release` in Ubuntu 24.04, binary SHA-256 `6ebee517`, AVX2, 4 threads, F16 KV cache, thinking off, model file `9465e63a`. Scored on Modal. The laptop (6 threads) gives the same bits: 120 validation prompts beforehand, and 40 test prompts with the calibrated probe afterwards.
- **Seed.** `0xd8b60667`, the first 8 hex digits of the hash that the commit fixing the bars had in development. It drives the bootstraps.

Raw data: [`data/probe-m2/`](data/probe-m2/): `result-2026-12-04.json`, every score (`scores-*.jsonl`), and the probe with its calibration.
