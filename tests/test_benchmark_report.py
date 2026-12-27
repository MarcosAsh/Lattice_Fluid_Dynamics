"""Regression tests for benchmark report path handling without requiring a GPU."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "simulation" / "test" / "benchmark.sh"
BENCHMARK_NOTES = "# Hand-written benchmark notes\n\nSuperseded; keep this section.\n"


@pytest.fixture
def workspace(tmp_path):
    # Mirror the script's expected working directories with a fake simulator.
    simulation = tmp_path / "simulation"
    simulation.mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    notes = docs / "BENCHMARK.md"
    notes.write_text(BENCHMARK_NOTES)
    binary = simulation / "fake-simulator"
    binary.write_text(
        "#!/bin/bash\n"
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == --manifest=* ]]; then\n'
        "    printf '{}\\n' > \"${arg#--manifest=}\"\n"
        "  fi\n"
        "done\n"
    )
    binary.chmod(0o755)
    return simulation, notes, binary


def run_benchmark(workspace, report=None):
    simulation, _, binary = workspace
    env = os.environ.copy()
    env.pop("BENCHMARK_REPORT", None)
    if report is not None:
        env["BENCHMARK_REPORT"] = str(report)
    subprocess.run(["bash", str(SCRIPT), str(binary)], cwd=simulation, env=env, check=True)


def test_default_report_does_not_overwrite_docs(workspace):
    simulation, notes, _ = workspace
    run_benchmark(workspace)
    assert notes.read_text() == BENCHMARK_NOTES
    report = simulation / "test" / "benchmark_results" / "BENCHMARK.md"
    assert report.read_text().startswith("# Benchmark Results")
    assert (report.parent / "results.csv").read_text().count("\n") == 16


def test_report_can_explicitly_target_docs(workspace):
    _, notes, _ = workspace
    run_benchmark(workspace, "../docs/BENCHMARK.md")
    assert notes.read_text().startswith("# Benchmark Results")


def test_report_creates_requested_parent_directory(workspace):
    simulation, notes, _ = workspace
    report = simulation / "another output" / "results.md"
    run_benchmark(workspace, report)
    assert notes.read_text() == BENCHMARK_NOTES
    assert report.read_text().startswith("# Benchmark Results")
