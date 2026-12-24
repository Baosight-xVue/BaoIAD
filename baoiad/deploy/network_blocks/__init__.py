"""Opt-in, fixed-shape network components with explicit ATen custom operators.

This subpackage is separate from standard graph export, the PatchCore ONNX
adapter and input projection checks. Runtime graph execution requires PyTorch.
"""

from .api import NetworkComponent, export_component, load_component

__all__ = ["NetworkComponent", "export_component", "load_component"]
