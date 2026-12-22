"""Which CI jobs a change needs, from the paths it touches.

    python3 .github/scripts/changes.py BASE HEAD [--pull-request] >> "$GITHUB_OUTPUT"

Prints code=, tsan=, slice=, gate= and fuzz= as true or false. `code` (builds, clang-tidy, Arm) is
false only when every changed path is documentation. With no BASE, or one that isn't an ancestor
of HEAD, everything runs. A pull request always runs the slice. Standard library only.
"""

import re
import subprocess
import sys

DOCS = re.compile(r"^(docs/|results/[^/]+\.md$|[^/]+\.md$|LICENSE$|NOTICE$)")
BUILD = r"cmake/|CMakeLists\.txt|CMakePresets\.json|\.github/(workflows/ci\.yml|scripts/)"
GROUPS = {
    "tsan": re.compile(
        r"^(src/(kernels/(thread_pool|include/tunvord/kernels/thread_pool)|model|runtime|server|observe|intervene)"
        r"|tests/unit/(kernels/thread_pool|model|runtime|server|intervene)|" + BUILD + ")"
    ),
    "slice": re.compile(
        r"^(src/(kernels|gguf|model)/|tests/tools/pr_slice\.cpp|tests/fixtures/pr-slice-"
        r"|python/src/tunvord/reference/(convert|pr_slice)\.py|models\.toml|" + BUILD + ")"
    ),
    "gate": re.compile(
        r"^(src/(kernels|gguf|tokenizer|chat|model|observe|monitor|runtime)/|src/cli/(offline|catalog)"
        r"|results/data/monitor-gate[^/]*/|results/data/.*calibrated\.probe\.safetensors$"
        r"|python/src/tunvord/(gate|probes/probefile)|uv\.lock$|\.github/workflows/monitor-gate\.yml|" + BUILD + ")"
    ),
    "fuzz": re.compile(
        r"^(src/(gguf|tokenizer|chat|observe|monitor|server|intervene)/|tests/fuzz/|scripts/fuzz_smoke\.sh|"
        + BUILD
        + ")"
    ),
}


def needed(paths: list[str] | None, pull_request: bool = False) -> dict[str, bool]:
    """The jobs to run; None means the change isn't known, so all of them."""
    if paths is None:
        return {"code": True} | {name: True for name in GROUPS}
    code = any(not DOCS.match(p) for p in paths)
    jobs = {"code": code} | {name: any(g.match(p) for p in paths) for name, g in GROUPS.items()}
    return jobs | {"slice": True} if pull_request else jobs


def changed_paths(base: str, head: str) -> list[str] | None:
    if not base or subprocess.run(["git", "merge-base", "--is-ancestor", base, head], check=False).returncode != 0:
        return None
    # Without rename detection, a file moved out of a watched folder still shows its old path.
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, head], capture_output=True, text=True, check=True
    )
    return [p for p in out.stdout.split("\0") if p]


def main() -> int:
    base, head = sys.argv[1], sys.argv[2]
    jobs = needed(changed_paths(base, head), pull_request="--pull-request" in sys.argv[3:])
    for name, run in jobs.items():
        print(f"{name}={'true' if run else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
