from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _heading_positions(text: str, headings: list[str]) -> list[int]:
    positions = []
    for heading in headings:
        pos = text.find(heading)
        assert pos != -1, f"missing heading: {heading}"
        positions.append(pos)
    return positions


def test_readme_leads_with_the_v4_experiments():
    root = _repo_root()
    readme = (root / "README.md").read_text(encoding="utf-8")
    top = "\n".join(readme.splitlines()[:16])

    assert "# ITBound" in top
    assert "https://arxiv.org/abs/2601.17160" in top
    assert "essentially bounded outcome function" in top
    assert "arxiv-v4-fitted-intervals.png" in top
    assert "arxiv-v4-sample-size.png" in readme
    assert "(reproduction/arxiv_v4/results/cate-summary.csv)" in readme
    assert "(reproduction/arxiv_v4/README.md)" in readme

    positions = _heading_positions(
        readme,
        [
            "## Experiments for the v4 revision",
            "### Fitted intervals",
            "### Debiasing and sample size",
            "### Two-arm evaluation",
            "## Reproduce the v4 experiments",
            "## Use the released package",
            "## Citation",
        ],
    )
    assert positions == sorted(positions)
    reproduction = readme[positions[4] : positions[5]]
    assert "python -m pip install '.[experiments]'" in reproduction
    assert "itbound reproduce --outdir itbound-paper-figures" in reproduction
    quickstart = readme[positions[5] : positions[6]]
    assert "python -m pip install itbound" in quickstart
    assert "itbound example --out /tmp/itbound_example.csv" in quickstart
    assert (
        "itbound quick --data /tmp/itbound_example.csv --treatment a --outcome y --covariates x1,x2 --outdir /tmp/itbound_quick"
        in quickstart
    )


def test_citation_metadata_matches_paper_source_of_truth():
    root = _repo_root()
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")

    assert '{ name = "Bogyeong Kang" }' in pyproject
    assert "family-names: Kang" in citation
    assert "given-names: Bogyeong" in citation
    assert "https://arxiv.org/abs/2601.17160" in citation
