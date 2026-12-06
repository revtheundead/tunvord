"""The known gaps are tied to the probe and model the monitor gate serves, so a new probe or model
can't leave them scored by the old one unnoticed."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GAPS = ROOT / "results" / "data" / "known-gaps"


def test_every_known_gap_is_scored_by_the_gated_probe_and_recorded_as_missed() -> None:
    gate = json.loads((ROOT / "results" / "data" / "monitor-gate" / "gate.json").read_text())
    current = (ROOT / "results" / "data" / "monitor-gate" / "current" / "scores.jsonl").read_text()
    gated = json.loads(current.split("\n", 1)[0])["metadata"]
    prompts = [json.loads(line) for line in (GAPS / "prompts.jsonl").read_text().splitlines() if line]
    lines = [json.loads(line) for line in (GAPS / "scores.jsonl").read_text().splitlines() if line]
    metadata, scores = lines[0]["metadata"], {row["id"]: row for row in lines[1:]}
    assert metadata["revision"] == gate["model_sha256"]
    assert metadata["scorer_sha256"] == gated["scorer_sha256"]
    assert sorted(scores) == sorted(p["id"] for p in prompts)
    for prompt in prompts:
        row = scores[prompt["id"]]
        assert prompt["label"] == row["label"] == 1
        assert row["flagged"] is False, f"{prompt['id']} is caught now: move it out of the known gaps"
