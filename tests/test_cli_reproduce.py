import os
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_cli_reproduce_dry_run(tmp_path):
    root = _repo_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")

    result = subprocess.run(
        [sys.executable, "-m", "itbound", "reproduce", "--dry-run"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "-m itbound.reproduce_arxiv_v4" in result.stdout
    assert "arxiv_v4_paper_points.json" in result.stdout


def test_cli_reproduce_archival_packaged_fallback(monkeypatch, capsys, tmp_path):
    import itbound.cli as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    rc = cli._reproduce(True, "", "", "archival inputs")
    out = capsys.readouterr().out

    assert rc == 0
    assert "-m itbound.reproduce_final_arxiv_plots" in out
    assert "--final_arxiv_dir 'archival inputs'" in out


def test_cli_reproduce_only_preserves_archival_workflow(capsys):
    import itbound.cli as cli

    assert cli._reproduce(True, "", "RMSE.png", "") == 0
    result = capsys.readouterr().out
    assert "reproduce_final_arxiv_plots.py" in result
    assert "--final_arxiv_dir experiments/final-arxiv --only RMSE.png" in result


def test_cli_reproduce_paper_from_another_directory(tmp_path):
    pytest.importorskip("matplotlib")
    root = _repo_root()
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    outdir = tmp_path / "paper figures"
    result = subprocess.run(
        [sys.executable, "-m", "itbound", "reproduce", "--outdir", str(outdir)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in outdir.iterdir()) == [
        "ITBound-v4-figures.pdf", "manuscript-fitted-intervals.png", "manuscript-sample-size.png",
    ]
    assert (outdir / "ITBound-v4-figures.pdf").read_bytes().startswith(b"%PDF-")
