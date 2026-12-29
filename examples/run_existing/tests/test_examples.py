from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


EXAMPLE = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = EXAMPLE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_deployment_comparison_passes_and_intentional_change_fails(tmp_path):
    module = load_script("deployment_regression")
    args = module.parser().parse_args(["--output-dir", str(tmp_path)])

    result = module.run(args)

    assert result["positive"]["all_within_tolerance"] is True
    negative = result["intentional_negative"]["comparison"]
    assert negative["all_within_tolerance"] is False
    assert negative["fields"]["pred_score"]["within_tolerance"] == 0
    assert negative["fields"]["pred_anomaly_map"]["within_tolerance"] == 1
    assert (tmp_path / "deployment-regression.json").is_file()


def test_existing_method_command_delegates_to_baoiad_test_entry(tmp_path):
    module = load_script("run_existing")
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "test.py").write_text("# fixture\n")
    config = tmp_path / "config.py"
    checkpoint = tmp_path / "checkpoint.pth"
    data_root = tmp_path / "data"
    config.write_text("model = {}\n")
    checkpoint.write_bytes(b"checkpoint")
    data_root.mkdir()
    args = argparse.Namespace(
        config=str(config),
        checkpoint=str(checkpoint),
        data_root=str(data_root),
        work_dir=str(tmp_path / "work"),
        trusted_checkpoint=False,
        cfg_options=["test_dataloader.batch_size=1"],
    )

    command, environment = module.build_command(args, root)

    assert command[1] == str(root / "tools" / "test.py")
    assert command[2:4] == [str(config), str(checkpoint)]
    assert "--cpu" in command and "--offline" in command
    assert command[-2:] == ["--cfg-options", "test_dataloader.batch_size=1"]
    assert environment["BAOIAD_DATA_ROOT"] == str(data_root)


def test_quick_demo_builds_complete_synthetic_mvtec_layout(tmp_path):
    module = load_script("quick_demo")

    module.make_demo_dataset(tmp_path)

    category = tmp_path / "mvtec_ad" / "bottle"
    assert len(list((category / "train" / "good").glob("*.png"))) == 4
    assert (category / "test" / "good" / "000.png").is_file()
    assert (category / "test" / "crack" / "001.png").is_file()
    assert (category / "ground_truth" / "crack" / "001_mask.png").is_file()
