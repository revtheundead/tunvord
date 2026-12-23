"""Which CI jobs a change needs, from the paths it touches.

    python3 .github/scripts/changes.py BASE HEAD [--pull-request] [--light] [--draft] >> "$GITHUB_OUTPUT"

Prints code=, heavy=, tsan=, slice=, gate= and fuzz= as true or false. `code` (the viewer and the
GCC build) is false only when every changed path is documentation; `heavy` (Clang, sanitizers, Arm,
the other toolchains) follows it. With no BASE, or one that isn't an ancestor of HEAD, everything
runs. A pull request always runs the slice. --light, for repositories whose minutes are limited,
leaves only `code`; --draft leaves nothing but lint. Standard library only.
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


def needed(
    paths: list[str] | None, pull_request: bool = False, light: bool = False, draft: bool = False
) -> dict[str, bool]:
    """The jobs to run; None means the change isn't known, so all of them."""
    code = paths is None or any(not DOCS.match(p) for p in paths)
    jobs = {"code": code, "heavy": code}
    jobs |= {name: paths is None or any(g.match(p) for p in paths) for name, g in GROUPS.items()}
    if pull_request:
        jobs["slice"] = True
    return {name: run and not draft and (name == "code" or not light) for name, run in jobs.items()}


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
    flags = sys.argv[3:]
    jobs = needed(
        changed_paths(base, head),
        pull_request="--pull-request" in flags,
        light="--light" in flags,
        draft="--draft" in flags,
    )
    for name, run in jobs.items():
        print(f"{name}={'true' if run else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
