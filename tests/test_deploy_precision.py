"""Regression tests for scoped native deployment arithmetic."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from baoiad.deploy.native import NativeModel
from baoiad.deploy.precision import deployment_math_policy, deployment_precision


class _Torch:
    contexts = []
    backends = SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
        cudnn=SimpleNamespace(allow_tf32=True),
    )

    @classmethod
    @contextmanager
    def no_grad(cls):
        cls.contexts.append("no_grad")
        yield

    @classmethod
    @contextmanager
    def enable_grad(cls):
        cls.contexts.append("enable_grad")
        yield


def _reset_flags(*, matmul=True, cudnn=True):
    _Torch.backends.cuda.matmul.allow_tf32 = matmul
    _Torch.backends.cudnn.allow_tf32 = cudnn
    _Torch.contexts.clear()


def test_cuda_precision_disables_tf32_and_restores_distinct_prior_flags():
    _reset_flags(matmul=True, cudnn=False)

    with deployment_precision("cuda:1", _Torch):
        assert _Torch.backends.cuda.matmul.allow_tf32 is False
        assert _Torch.backends.cudnn.allow_tf32 is False

    assert _Torch.backends.cuda.matmul.allow_tf32 is True
    assert _Torch.backends.cudnn.allow_tf32 is False


def test_cuda_precision_restores_flags_after_prediction_failure():
    _reset_flags()

    with pytest.raises(RuntimeError, match="prediction failed"):
        with deployment_precision("cuda", _Torch):
            raise RuntimeError("prediction failed")

    assert _Torch.backends.cuda.matmul.allow_tf32 is True
    assert _Torch.backends.cudnn.allow_tf32 is True


def test_author_cudnn_opt_in_keeps_matmul_tf32_disabled_and_restores_flags():
    _reset_flags(matmul=True, cudnn=False)

    with deployment_precision("cuda:0", _Torch, cudnn_allow_tf32=True):
        assert _Torch.backends.cuda.matmul.allow_tf32 is False
        assert _Torch.backends.cudnn.allow_tf32 is True

    assert _Torch.backends.cuda.matmul.allow_tf32 is True
    assert _Torch.backends.cudnn.allow_tf32 is False
    policy = deployment_math_policy("cuda:0", cudnn_allow_tf32=True)
    assert policy["cuda_matmul_tf32_enabled"] is False
    assert policy["cudnn_tf32_enabled"] is True


def test_cpu_precision_does_not_access_cuda_backends():
    class CpuTorch:
        pass

    with deployment_precision("cpu", CpuTorch):
        pass

    assert deployment_math_policy("cpu") == {
        "fp32_tf32_enabled": None,
        "scope": "CPU deployment inference",
    }


def test_native_cuda_prediction_combines_gradient_and_precision_contexts():
    _reset_flags()

    class Model:
        def __call__(self, inputs, *, data_samples=None, mode=None):
            assert inputs == "inputs"
            assert data_samples is None
            assert mode == "predict"
            assert _Torch.backends.cuda.matmul.allow_tf32 is False
            assert _Torch.backends.cudnn.allow_tf32 is False
            return "prediction"

    native = NativeModel(
        model=Model(),
        cfg={},
        pipeline=None,
        pipeline_cfg=[],
        device="cuda:0",
        compose_type=object,
        pseudo_collate=None,
        torch_module=_Torch,
        predict_requires_grad=True,
    )

    assert native.predict_tensors("inputs") == "prediction"
    assert _Torch.contexts == ["enable_grad"]
    assert _Torch.backends.cuda.matmul.allow_tf32 is True
    assert _Torch.backends.cudnn.allow_tf32 is True
    assert native.math_policy == {
        "fp32_tf32_enabled": False,
        "scope": "CUDA deployment inference",
    }


def test_native_cuda_prediction_restores_precision_when_model_raises():
    _reset_flags()

    class FailingModel:
        def __call__(self, _inputs, *, data_samples=None, mode=None):
            assert data_samples is None
            assert mode == "predict"
            assert _Torch.backends.cuda.matmul.allow_tf32 is False
            raise ValueError("model failure")

    native = NativeModel(
        model=FailingModel(),
        cfg={},
        pipeline=None,
        pipeline_cfg=[],
        device="cuda",
        compose_type=object,
        pseudo_collate=None,
        torch_module=_Torch,
    )

    with pytest.raises(ValueError, match="model failure"):
        native.predict_tensors("inputs")

    assert _Torch.contexts == ["no_grad"]
    assert _Torch.backends.cuda.matmul.allow_tf32 is True
    assert _Torch.backends.cudnn.allow_tf32 is True


@pytest.mark.parametrize('detector,conv,matmul', [
    ('AnomalyCLIPAuthorDeployDetector', 'cudnn_tf32_enabled', 'cuda_matmul_tf32_enabled'),
    ('AnomalyDINOAuthorSealedDetector', 'cudnn_tf32', 'cuda_matmul_tf32'),
])
@pytest.mark.parametrize('enabled', [True, False])
def test_author_reload_respects_separate_cuda_flags(detector, conv, matmul, enabled):
    from baoiad.deploy.bundle import _restore_cuda_policy

    metadata = {'detector_type': detector, 'arithmetic_policy': {conv: enabled, matmul: False}}
    options = {'unchanged': 17}
    _restore_cuda_policy(metadata, options)
    assert options == {'unchanged': 17, 'native_cuda_cudnn_tf32': enabled}
    with pytest.raises(ValueError, match='different cuDNN'):
        _restore_cuda_policy(metadata, {'native_cuda_cudnn_tf32': not enabled})
    for bad in [{conv: 1, matmul: False}, {conv: True}, {matmul: False}, {conv: True, matmul: True}]:
        with pytest.raises(ValueError, match='unsupported'):
            _restore_cuda_policy(dict(metadata, arithmetic_policy=bad), {})


def test_author_reload_does_not_guess_from_device_or_model():
    from baoiad.deploy.bundle import _restore_cuda_policy

    options = {}
    _restore_cuda_policy({'detector_type': 'AnomalyCLIPAuthorDeployDetector',
                          'arithmetic_policy': {'fp32_tf32_enabled': None}}, options)
    _restore_cuda_policy({'detector_type': 'Other',
                          'arithmetic_policy': {'cudnn_tf32_enabled': True,
                                                'cuda_matmul_tf32_enabled': False}}, options)
    assert options == {}
