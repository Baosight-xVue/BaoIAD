"""Check the offline GANomaly example's input layout."""

from examples.ganomaly.quick_demo import make_demo_dataset


def test_quick_demo_builds_complete_synthetic_mvtec_layout(tmp_path):
    make_demo_dataset(tmp_path)

    category = tmp_path / "mvtec_ad" / "bottle"
    assert len(list((category / "train" / "good").glob("*.png"))) == 4
    assert (category / "test" / "good" / "000.png").is_file()
    assert (category / "test" / "crack" / "001.png").is_file()
    assert (category / "ground_truth" / "crack" / "001_mask.png").is_file()
