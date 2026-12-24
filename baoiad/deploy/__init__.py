"""Lazy deployment APIs, usable without installing backend extras."""

def export_bundle(*args, **kwargs):
    from .bundle import export_bundle as export
    return export(*args, **kwargs)


def load_bundle(path, **kwargs):
    from .bundle import DeploymentBundle
    return DeploymentBundle(path, **kwargs)


__all__ = ['export_bundle', 'load_bundle']
