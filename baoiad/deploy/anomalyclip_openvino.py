"""Export the released AnomalyCLIP author graph from its native BaoIAD bundle.

The graph has a fixed FP32 518x518 B1 input. OpenVINO handles the graph and
its residual operations. The host supplies six types of CPU operators and
the existing postprocessor. No historical graph template is needed.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import os
import shutil
import tempfile
import time

from .bundle import DeploymentBundle, file_sha256, write_json

_OPERATORS = ("BaoClipAttention", "BaoClipDualAttention", "BaoClipImageScore",
              "BaoClipMLP", "BaoClipPatchMap", "BaoClipTokens")
_IR = "graph/0/graph.xml"


def policy(manifest_sha256: str):
    """Provide the expected operator definitions for a caller-pinned export."""
    if (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in manifest_sha256)):
        raise ValueError("Provide the trusted export manifest SHA-256.")
    from .ov_ops import operator_types

    return dict(format="openvino", manifest=manifest_sha256, threads=2,
                graphs={_IR: []}, libraries={}, operators={_IR: list(_OPERATORS)},
                operator_types=operator_types("anomalyclip", _OPERATORS),
                disable_snippets=True)


def _graph():
    outputs = ["float32", "float32"]
    graph = dict(
        schema_version=1, format="openvino", precision="fp32",
        input_names=["input"], input_shape=[1, 3, 518, 518],
        input_dtype="float32", dynamic_batch=False, output_names=["output_0", "output_1"],
        output_tree=dict(kind="tuple", children=[dict(kind="tensor"), dict(kind="tensor")]),
        output_shapes=[[1], [1, 518, 518]], output_dtypes=outputs,
        execution_scope="component_graph", preserves_native_downstream=True,
        artifact="graph.xml", artifacts=["graph.xml", "graph.bin"],
    )
    return dict(component="author_graph", input_layout=dict(kind="tensor"),
                graph_root="graph/0", graph=graph, native_output_dtypes=outputs)


def _copy_native_files(src, staging, files):
    for name, expected in files.items():
        source = (src / name).resolve(strict=True)
        target = (staging / name).resolve()
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or not source.is_relative_to(src) or not target.is_relative_to(staging)
                or target.exists() or target == staging / "bundle.json"
                or target.is_relative_to(staging / "graph")):
            raise ValueError(f"Invalid native asset {name}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_sha256(target) != expected:
            raise ValueError(f"Native asset changed while exporting {name}.")


def export(root, output, *, trusted=False) -> str:
    """Publish a new bundle and return its manifest digest for future reloads.

    This function constructs an IR from weights and the fixed author layout.
    It never predicts on examples. Compare both models after independent reload.
    """
    src = Path(root).expanduser().resolve(strict=True)
    dest = Path(output).expanduser().resolve()
    if dest.exists() or dest.is_relative_to(src):
        raise ValueError("Use a new directory outside the native bundle.")
    raw = json.loads((src / "bundle.json").read_bytes())
    if (raw.get("method") != "anomalyclip" or raw.get("format") != "torch"
            or raw.get("precision") != "fp32"
            or raw.get("catalog_graph_components") != ["author_graph"]):
        raise ValueError("Expected a native FP32 AnomalyCLIP author_graph bundle.")
    started = time.perf_counter()
    bundle = DeploymentBundle(src, device="cpu", trusted=trusted)
    meta = deepcopy(bundle.metadata)
    if meta != raw:
        raise ValueError("Manifest changed since selection of the native graph.")
    from .ov_ops import anomalyclip

    dest.parent.mkdir(exist_ok=True, parents=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    try:
        names = anomalyclip.export_author_graph(bundle.native.model.author_graph, staging / "graph/0")
        if sorted(names) != list(_OPERATORS):
            raise ValueError("Unexpected AnomalyCLIP operator set.")
        _copy_native_files(src, staging, meta["files"])
        for name in (_IR, "graph/0/graph.bin"):
            meta["files"][name] = file_sha256(staging / name)
        graph = _graph()
        meta.update(
            format="openvino", device="cpu", precision="fp32",
            reexport_source_sha256=bundle.identity["manifest_sha256"],
            arithmetic_policy=dict(fp32_tf32_enabled=None, scope="CPU deployment inference"),
            graphs=[graph], graph_components=["author_graph"], graph_count=1,
            component=graph["component"], graph_root=graph["graph_root"],
            graph=graph["graph"], native_output_dtypes=graph["native_output_dtypes"],
            native_remaining_components=[], execution_scope="network_backend_with_native_scoring",
            fp32_author_stages=dict(operators=names, graph_source=file_sha256(Path(anomalyclip.__file__)),
                                    runtime="OpenVINO CPU plus host ATen operators"),
            export_seconds=time.perf_counter() - started,
        )
        write_json(staging / "bundle.json", meta)
        pin = file_sha256(staging / "bundle.json")
        if dest.exists():
            raise FileExistsError(dest)
        os.rename(staging, dest)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return pin
