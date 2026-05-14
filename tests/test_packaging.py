import subprocess
import tarfile
from pathlib import Path


def test_sdist_includes_markdown_report_fixtures(tmp_path: Path) -> None:
    result = subprocess.run(
        ["uv", "build", "--sdist", "--out-dir", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    sdist = next(tmp_path.glob("autowiki-*.tar.gz"))
    with tarfile.open(sdist) as archive:
        names = set(archive.getnames())

    assert any(name.endswith("README.md") for name in names)
    assert any(name.endswith("CHANGELOG.md") for name in names)
    assert any(name.endswith("LICENSE") for name in names)
    assert any(name.endswith("tests/fixtures/reports/langgraph.md") for name in names)
    assert any(name.endswith("tests/fixtures/wiki/LangGraph.md") for name in names)
