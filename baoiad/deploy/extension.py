"""Explicitly opted-in, digest-pinned runtime extensions for retained deployment bundles."""
from __future__ import annotations

from pathlib import Path


def checked_loader(root, metadata, device, policy):
    """Return a per-bundle loader. Loading a shared object executes native code.

    The caller supplies trusted digests separately. A bundle cannot opt itself in.
    """
    from .backends import load_graph
    from .bundle import file_sha256

    backend = metadata['format']
    if backend == 'onnx' and str(device).startswith('cuda') and policy.get('device') == device:
        return _checked_cuda_onnx(root, metadata, device, policy)
    if device != 'cpu' or backend not in {'onnx', 'openvino', 'paddle'} or metadata['precision'] != 'fp32':
        raise ValueError('CPU extensions require FP32 ONNX, OpenVINO or Paddle.')
    if policy.get('format', 'onnx') != backend:
        raise ValueError('Extension policy does not match this graph format.')
    if file_sha256(root / 'bundle.json') != policy.get('manifest'):
        raise ValueError('Extension policy belongs to another export.')
    registered = policy['libraries']
    classes = policy.get('operator_types', {})
    if not isinstance(classes, dict) or (classes and backend != 'openvino'):
        raise ValueError('Only explicit OpenVINO operator classes are supported.')
    for name, cls in classes.items():
        if not isinstance(cls, type) or cls.__name__ != name:
            raise ValueError('Pass operator classes from the trusted host, never module paths.')
    dependencies = policy.get('dependencies', {})
    if not isinstance(registered, dict) or not (registered or classes):
        raise ValueError('Missing approved runtime extensions.')
    resolved = {}
    if not isinstance(dependencies, dict) or set(dependencies) & set(registered):
        raise ValueError('Invalid extension dependencies.')
    for item, digest in {**dependencies, **registered}.items():
        path = (root / item).resolve(strict=True)
        if (Path(item).is_absolute() or not path.is_relative_to(root)
                or metadata['files'].get(item) != digest or file_sha256(path) != digest):
            raise ValueError(f'Invalid or changed runtime extension {item}.')
        resolved[item] = path
    budget = policy.get('threads', 2)
    if type(budget) is not int or not 1 <= budget <= 64:
        raise ValueError('Invalid CPU extension thread count.')
    mapping = policy['graphs']
    if not isinstance(mapping, dict) or not mapping or any(not isinstance(a, list) for a in mapping.values()):
        raise ValueError('Missing graph to library mapping.')
    if {name for group in mapping.values() for name in group} != set(registered):
        raise ValueError('Incomplete extension policy.')
    names = policy.get('operators', {})
    disable = policy.get('disable_snippets', False)
    if backend == 'openvino':
        if not isinstance(names, dict) or set(names) != set(mapping) or type(disable) is not bool:
            raise ValueError('Provide the expected operator names for each OpenVINO artifact.')
        if any(not isinstance(group, list) or not all(isinstance(tag, str) and tag for tag in group)
               for group in names.values()):
            raise ValueError('Invalid OpenVINO operator name.')
        if not set(classes).issubset(tag for group in names.values() for tag in group):
            raise ValueError('Unused OpenVINO operator classes.')
    if backend == 'paddle':
        loaded = _register_paddle(root, resolved, policy)
    observed = set()

    def loader(graph, directory, requested):
        artifact = (directory / graph['artifact']).resolve(strict=True)
        name = artifact.relative_to(root).as_posix()
        if (name not in mapping or graph.get('format') != backend or requested != device
                or graph.get('onnx_mode', 'standard') != 'standard'):
            raise ValueError(f'Unexpected graph in CPU policy {name}.')
        observed.add(name)
        opts = dict(libraries=[(resolved[key], registered[key]) for key in mapping[name]], threads=budget)
        if backend == 'paddle':
            execute = load_graph(graph, directory, requested)
            execute.runtime_info.update(
                runtime='Paddle Inference', version=loaded,
                active_operators=names[name], extension_sha256=[registered[k] for k in mapping[name]],
                requested_thread_budget=budget, cpu_profile=graph.get('paddle_cpu_profile', 'default'))
            if (metadata.get('method') == 'uflow' and name == 'graph/0/model.json'
                    and graph.get('input_shape') == [1, 752640] and 'baoiad_uflow_cpu_author' in names[name]):
                return _uflow_cait(execute)
            return execute
        if backend == 'openvino':
            opts.update(operators=names[name], disable_snippets=disable,
                        classes=[classes[tag] for tag in names[name] if tag in classes])
            return load_graph(graph, directory, requested, cpu_policy=opts)
        return load_graph(dict(graph, onnx_cpu_optimization_level=policy.get('optimization')),
                          directory, requested, cpu_policy=opts)

    def verify():
        if set(mapping) != observed:
            raise ValueError('Extension policy and actual graph set differ.')

    return loader, verify



def _checked_cuda_onnx(root, metadata, device, policy):
    """Pin a single CUDA graph and its ordered host-supplied shared objects.

    Some original author exports kept libraries outside the model directory.
    Only the trusted host provides paths and hashes, never a bundle field.
    """
    from .backends import load_graph
    from .bundle import file_sha256

    if (metadata['precision'] != 'fp32' or policy.get('format') != 'onnx'
            or policy.get('manifest') != file_sha256(root / 'bundle.json')
            or set(policy) != {'format', 'device', 'manifest', 'graph', 'graph_sha256', 'extensions'}):
        raise ValueError('Expected a trusted manifest for an FP32 CUDA ONNX graph.')
    name = policy['graph']
    if not isinstance(name, str) or metadata['files'].get(name) != policy['graph_sha256']:
        raise ValueError('Unexpected CUDA ONNX graph digest.')
    supplied = policy['extensions']
    if not isinstance(supplied, (tuple, list)) or not supplied:
        raise ValueError('An ordered list of approved CUDA extensions is required.')
    trusted = []
    for f, pin in supplied:
        if not Path(f).is_absolute():
            raise ValueError('Specify an absolute host path to each CUDA extension.')
        lib = Path(f).resolve(strict=True)
        if not lib.is_file() or file_sha256(lib) != pin or (lib, pin) in trusted:
            raise ValueError('Modified or duplicate CUDA extension.')
        trusted.append((lib, pin))
    seen = []

    def loader(graph, directory, requested):
        artifact = (directory / graph['artifact']).resolve(strict=True)
        if (seen or requested != device or graph.get('format') != 'onnx'
                or graph.get('precision') != 'fp32' or graph.get('onnx_mode', 'standard') != 'standard'
                or not artifact.is_relative_to(root) or artifact.relative_to(root).as_posix() != name
                or file_sha256(artifact) != policy['graph_sha256']):
            raise ValueError('Unexpected graph in the CUDA extension policy.')
        seen.append(name)
        return load_graph(graph, directory, requested, cuda_extensions=tuple(trusted))

    def verify():
        if seen != [name]:
            raise ValueError('Missing CUDA ONNX graph.')

    return loader, verify


def _register_paddle(root, resolved, policy):
    """Register the exact allowlisted CPU operators in a fresh process."""
    from .backends import _explicit_thread_budget

    expected = policy['registrations']
    if not isinstance(expected, dict) or set(expected) != set(policy['libraries']):
        raise ValueError('Unpaired Paddle extension registrations.')
    if _explicit_thread_budget() != policy['threads']:
        raise ValueError('The Paddle CPU thread budget differs from this policy.')
    if set(policy['operators']) != set(policy['graphs']):
        raise ValueError('Paddle graph/operator coverage differs.')
    for graph, libraries in policy['graphs'].items():
        path = (root / graph).resolve(strict=True)
        if Path(graph).is_absolute() or not path.is_relative_to(root) or path.suffix != '.json':
            raise ValueError('Only explicitly registered Paddle JSON graphs are supported.')
        declared = policy['operators'][graph]
        if not isinstance(declared, list) or any(not isinstance(tag, str) or not tag for tag in declared):
            raise ValueError('Invalid Paddle operator contract.')
        if not set(declared).issubset(name for lib in libraries for name in expected[lib]):
            raise ValueError('The approved plugin set does not implement the requested operations.')
        content = path.read_bytes()
        if any(name.encode() not in content for name in declared):
            raise ValueError('A registered Paddle operator is missing from its graph.')
    import paddle
    from paddle.utils.cpp_extension.extension_utils import load_op_meta_info_and_register_op

    if paddle.__version__ != policy['version'] or paddle.device.get_device() != 'cpu':
        raise ValueError('Unexpected Paddle runtime or device.')
    for item, names in expected.items():
        registered = load_op_meta_info_and_register_op(str(resolved[item]))
        if not names or sorted(tag.rsplit('.', 1)[-1] for tag in registered) != sorted(names):
            raise ValueError('The Paddle plugin registered a different operator set.')
    return paddle.__version__


def _uflow_cait(execute):
    """The retained B1 CaiT PIR consumes both image scales packed by the host."""
    import numpy as np
    import torch
    from torch.nn.functional import interpolate

    def infer(image):
        if image.shape != (1, 3, 448, 448) or image.dtype != np.float32:
            raise ValueError("U-Flow CaiT requires a single 448 x 448 FP32 RGB input.")
        full = torch.from_numpy(image)
        small = interpolate(full, size=(224, 224), mode="bicubic", align_corners=True)
        packed = torch.cat((full.flatten(1), small.flatten(1)), dim=1)
        return execute(packed.numpy())

    infer.runtime_info = dict(execute.runtime_info, host_resize="bicubic 224 align_corners=True",
                              packed_input=[1, 752640])
    return infer
