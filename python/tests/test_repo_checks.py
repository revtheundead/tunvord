"""The repo checks catch what they are for, and pass on this repository."""

from pathlib import Path

import check_cxx_features
import check_licences
import check_perf_markers

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_the_repository_passes_every_check():
    assert check_perf_markers.problems(ROOT) == []
    assert check_licences.problems(ROOT) == []
    assert check_cxx_features.problems(ROOT) == []


def test_intrinsics_need_a_marker_a_results_page_and_a_scalar_reference_test(tmp_path):
    write(tmp_path / "src/kernels/avx2.cpp", "#include <immintrin.h>\n")
    assert "without a // PERF" in check_perf_markers.problems(tmp_path)[0]
    write(tmp_path / "src/kernels/avx2.cpp", "#include <immintrin.h>\n// PERF(results/q8.md): q8_matvec\n")
    found = check_perf_markers.problems(tmp_path)
    assert any("doesn't exist" in p for p in found)
    assert any("q8_matvec" in p for p in found)
    write(tmp_path / "results/q8.md", "# q8\n")
    write(tmp_path / "tests/unit/kernels/q8_test.cpp", "TEST(Q8, ScalarReference) { q8_matvec(); }\n")
    assert check_perf_markers.problems(tmp_path) == []


def test_a_pin_without_a_licence_row_fails(tmp_path):
    write(tmp_path / "cmake/deps.cmake", "FetchContent_Declare(zlib\n  URL x)\n")
    write(tmp_path / "DEPENDENCIES.md", "| Name | Version | Licence |\n|---|---|---|\n")
    assert check_licences.problems(tmp_path) != []
    write(tmp_path / "DEPENDENCIES.md", "| Name | Version | Licence |\n|---|---|---|\n| `zlib` | 1.3 | Zlib |\n")
    assert check_licences.problems(tmp_path) == []


def test_features_off_the_list_are_caught_and_listed_ones_pass(tmp_path):
    write(tmp_path / "src/a.cpp", "#include <print>\nint f(this auto self);\nauto n = 3uz;\n")
    assert len(check_cxx_features.problems(tmp_path)) == 3
    write(tmp_path / "src/a.cpp", "#include <expected>\nstd::expected<int, int> f();  // std::print in a comment\n")
    assert check_cxx_features.problems(tmp_path) == []
