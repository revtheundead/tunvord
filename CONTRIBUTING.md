# Contributing

tunvord is not taking outside contributions yet. This file describes how the project is built and checked, so the process is visible.

- Build and test with the CMake workflow presets in `README.md`. CI runs the same presets and is the source of truth for whether something builds or passes.
- Code is readable by default. Complex code goes only where a measurement demands it, behind a simple interface, with a plain reference implementation for its tests. A file with SIMD intrinsics carries a `// PERF(results/<page>.md): <kernel>` marker and has a scalar reference test.
- SIMD kernels are bit-identical to their scalar references, so a kernel change is accepted by an equality test, never by a tolerance.
- Errors go through `std::expected`, with no exceptions on the hot path. Only the C++23 features listed in `scripts/check_cxx_features.py` are used.
- Commit messages use `type(scope): summary`.
- `pre-commit install` runs the format and lint hooks before each commit.
