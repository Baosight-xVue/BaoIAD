"""Exercise the Core AI transport contract without requiring Apple hardware."""

from types import SimpleNamespace

import numpy as np
import pytest

from baoiad.deploy import backends


pytestmark = pytest.mark.offline


def metadata():
    return dict(format="coreai", artifact="graph.aimodel", precision="fp32",
                input_names=["input"], output_names=["output_0", "output_1"],
                entry_point="main", input_dtype="float32", input_shape=[1, 2])


def test_coreai_os_is_required(tmp_path, monkeypatch):
    (tmp_path / "graph.aimodel").touch()
    monkeypatch.setattr(backends.platform, "system", lambda: "Linux")

    with pytest.raises(backends.BackendUnavailableError, match="macOS 27"):
        backends.load_graph(metadata(), tmp_path, "cpu")


def test_coreai_orders_outputs_and_enforces_device(tmp_path, monkeypatch):
    (tmp_path / "graph.aimodel").touch()
    monkeypatch.setattr(backends.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(backends.platform, "mac_ver", lambda: ("27.0", (), "arm64"))
    monkeypatch.setattr(backends.platform, "machine", lambda: "arm64")

    class NDArray:
        def __init__(self, data):
            self.data = data

        def numpy(self):
            return self.data

    class AIModel:
        @staticmethod
        async def load(path, *, specialization_options):
            assert path == tmp_path / "graph.aimodel"
            assert specialization_options == "cpu_only"
            return AIModel()

        def load_function(self, name):
            assert name == "main"

            async def predict(inputs):
                value = inputs["input"].numpy()
                return {"output_1": NDArray(value + 2), "output_0": NDArray(value + 1)}

            return predict

    runtime = SimpleNamespace(
        AIModel=AIModel, NDArray=NDArray,
        SpecializationOptions=SimpleNamespace(
            is_supported=lambda: True, cpu_only=lambda: "cpu_only",
        ),
    )
    monkeypatch.setattr(backends, "require_backend_module", lambda *a, **kw: runtime)
    run = backends.load_graph(metadata(), tmp_path, "cpu")
    inputs = np.array([[2, 3]], dtype=np.float32)
    first, second = run(inputs)
    np.testing.assert_array_equal(first, inputs + 1)
    np.testing.assert_array_equal(second, inputs + 2)
    assert run.runtime_info["specialization"] == "cpu_only"
    with pytest.raises(backends.BackendConfigurationError, match="dtype"):
        run(inputs.astype(np.float64))
    with pytest.raises(backends.BackendConfigurationError, match="device"):
        backends.load_graph(metadata(), tmp_path, "cuda:0")
