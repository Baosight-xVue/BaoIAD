"""Explicit host operators for existing FP32 CPU OpenVINO graphs.

An operator name inside a model never triggers an import. Only a trusted caller
can request this registry and pass the result to DeploymentBundle.
"""
from importlib import import_module


def operator_types(method, names, *, arithmetic=None):
    """Resolve a precisely named set of operators from this package only."""
    sources = {
        "ast": ("ast",),
        "csflow": ("ast",),
        "draem": ("draem",),
        "uninet": ("ast", "destseg", "uninet"),
        "fre": ("ast", "fre"),
        "ganomaly": ("ast", "ganomaly"),
        "anomalyclip": ("anomalyclip",),
        "simplenet": ("features",),
        "supersimplenet": ("features",),
        "foundad": ("ast", "foundad"),
        "uflow": ("uflow",),
        "destseg": ("ast", "destseg"),
        "differnet": ("differnet",),
        "inpformer": ("inpformer",),
    }
    modules = [import_module(f".{key}", __name__) for key in sources[method]]
    result = {}
    for name in names:
        if not isinstance(name, str) or name.startswith("_"):
            raise ValueError("Unexpected OpenVINO operator name.")
        options = [vars(m)[name] for m in modules if name in vars(m)]
        if len(options) != 1 or not isinstance(options[0], type) or options[0].__module__ not in {
            m.__name__ for m in modules
        }:
            raise ValueError(f"Unsupported operator {name} for {method}.")
        result[name] = options[0]
    if method == "inpformer":
        if set(result) != {"InpformerAuthorCore"} or arithmetic is None:
            raise ValueError("INP-Former requires its registered FP32 library and approved SHA-256.")
        result["InpformerAuthorCore"] = modules[0].bind(*arithmetic)
    elif arithmetic is not None:
        raise ValueError(f"Unexpected arithmetic library for {method}.")
    return result
