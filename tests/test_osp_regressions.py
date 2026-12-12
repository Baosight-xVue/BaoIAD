import subprocess
import sys

import pytest

from baoiad.deploy.evaluation import compare_predictions
from tools.runtime_options import check_launcher, resume_checkpoint


def test_resume_requires_real_state(tmp_path):
    with pytest.raises(FileNotFoundError):
        resume_checkpoint(tmp_path)
    (tmp_path / "last_checkpoint").write_text("missing.pth")
    with pytest.raises(FileNotFoundError):
        resume_checkpoint(tmp_path)


def test_launcher(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError):
        check_launcher({})
    check_launcher({"launcher": "pytorch"})


def test_force_cpu():
    subprocess.run([sys.executable, "-c",
                    "from tools.runtime_options import select_cpu; select_cpu(); "
                    "from mmengine.device import get_device; assert get_device() == 'cpu'"], check=True)


def test_byte_and_value_comparison():
    a = [{"pred_score": -0.0}]
    b = [{"pred_score": 0.0}]
    result = compare_predictions(a, b)
    assert result["all_exact"] and not result["all_bitwise"]
    result = compare_predictions([{"pred_anomaly_map": [[0., 2.]]}],
                                 [{"pred_anomaly_map": [[1., 3.]]}])
    detail = result["rows"][0]["fields"]["pred_anomaly_map"]
    assert detail["first_outside"] == [0, 0]
    assert detail["max_relative"] == 0.5
    assert detail["zero_reference_mismatches"] == 1
