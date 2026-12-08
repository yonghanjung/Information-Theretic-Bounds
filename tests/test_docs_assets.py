from pathlib import Path


def test_experiment_images_are_public_and_tracked():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    raw_base = (
        "https://raw.githubusercontent.com/yonghanjung/"
        "Information-Theretic-Bounds/main/"
    )
    for image in (
        "docs/media/arxiv-v4-fitted-intervals.png",
        "docs/media/arxiv-v4-sample-size.png",
    ):
        assert raw_base + image in readme
        assert (root / image).is_file()

    assert (root / "docs/media/itbound-arxiv-v4-figures.pdf").is_file()
    assert (root / "docs/latex/figures/ribbon_ihdp.png").is_file()


def test_quickstart_links_to_its_demo_asset():
    root = Path(__file__).resolve().parents[1]
    quickstart = (root / "docs/quickstart.md").read_text(encoding="utf-8")
    assert "(media/quick-demo-v5.gif)" in quickstart
    assert (root / "docs/media/quick-demo-v5.gif").is_file()
