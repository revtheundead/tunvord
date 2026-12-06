"""The EEG colour map against its bar, in normal vision and simulated colour-vision deficiencies.

The map is the 256-entry mako table the viewer ships (src/theme/mako.json). Simulated with
colorspacious: deuteranopia, protanopia and tritanopia at severity 100 (Machado et al. 2009),
measured in CAM02-UCS. It passes if, in every view:

1. lightness J' rises strictly over all 256 entries, so order survives;
2. every adjacent pair of the 10 legend stops (entries spread evenly over the table) is at
   least 5 apart (delta E'), so neighbouring stops stay distinguishable;
3. J' spans at least 60 from the first entry to the last.

Usage: uv run python viewer/checks/mako.py [TABLE.json]. Exits 1 when any criterion fails.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from colorspacious import cspace_convert  # pyright: ignore[reportMissingTypeStubs]

TABLE = Path(__file__).resolve().parents[1] / "src/theme/mako.json"
MIN_STOP_DE = 5.0
MIN_J_SPAN = 60.0
STOPS = 10
VIEWS: dict[str, dict[str, Any] | None] = {
    "normal": None,
    "deuteranopia": {"name": "sRGB1+CVD", "cvd_type": "deuteranomaly", "severity": 100},
    "protanopia": {"name": "sRGB1+CVD", "cvd_type": "protanomaly", "severity": 100},
    "tritanopia": {"name": "sRGB1+CVD", "cvd_type": "tritanomaly", "severity": 100},
}


def load(path: Path) -> np.ndarray:
    text = json.loads(path.read_text(encoding="utf-8"))["hex"]
    if len(text) != 256 * 6:
        raise SystemExit(f"{path}: expected 256 colours, found {len(text) / 6}")
    return np.array([[int(text[i + k : i + k + 2], 16) / 255 for k in (0, 2, 4)] for i in range(0, len(text), 6)])


def ucs(rgb: np.ndarray, view: dict[str, Any] | None) -> np.ndarray:
    seen = rgb if view is None else np.clip(cspace_convert(rgb, view, "sRGB1"), 0, 1)
    return np.asarray(cspace_convert(seen, "sRGB1", "CAM02-UCS"))


def judge(lut: np.ndarray) -> tuple[dict[str, dict[str, float | bool]], list[str]]:
    stops = lut[np.linspace(0, len(lut) - 1, STOPS).round().astype(int)]
    results: dict[str, dict[str, float | bool]] = {}
    failures: list[str] = []
    for name, view in VIEWS.items():
        j = ucs(lut, view)[:, 0]
        de = np.linalg.norm(np.diff(ucs(stops, view), axis=0), axis=1)
        row: dict[str, float | bool] = {
            "j_rising": bool(np.all(np.diff(j) > 0)),
            "j_min_step": round(float(np.diff(j).min()), 3),
            "j_span": round(float(j[-1] - j[0]), 1),
            "min_stop_de": round(float(de.min()), 1),
        }
        results[name] = row
        if not row["j_rising"]:
            failures.append(f"{name}: J' doesn't rise strictly (smallest step {row['j_min_step']})")
        if float(de.min()) < MIN_STOP_DE:
            failures.append(f"{name}: adjacent stops {float(de.min()):.1f} apart, under {MIN_STOP_DE}")
        if float(j[-1] - j[0]) < MIN_J_SPAN:
            failures.append(f"{name}: J' spans {float(j[-1] - j[0]):.1f}, under {MIN_J_SPAN}")
    return results, failures


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else TABLE
    results, failures = judge(load(path))
    for name, row in results.items():
        print(
            f"{name:13} J' span {row['j_span']:5}  smallest J' step {row['j_min_step']:6}  "
            f"smallest stop dE' {row['min_stop_de']}"
        )
    if failures:
        print("\n".join(["mako fails its bar:", *failures]), file=sys.stderr)
        return 1
    print("mako meets its bar in every view")
    return 0


if __name__ == "__main__":
    sys.exit(main())
