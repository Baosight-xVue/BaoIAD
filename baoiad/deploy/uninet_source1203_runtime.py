"""Portable deployment of the accepted UniNet author seed1203 inference graph."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.machinery import ModuleSpec
from pathlib import Path
import sys
from threading import RLock
from types import ModuleType

from baoiad.models.detectors.uninet_author import UniNetAuthorDetector
from baoiad.registry import MODELS


_AUTHOR_FILES = {
    "Loss.py": "82eec70ab750ffb1891995f7012fb7402b40125b174ad48a3b037515d1dd06b9",
    "de_resnet.py": "4a45297ecd349c9494af170d4e812e04e5941a62f63f2e42efd71bd3c370aef0",
    "mechanism.py": "c67f46f542f9608c9c93589486ef6ffb779aa36bd86d75cf3f43d8f352fee6ef",
    "model.py": "96fd41b26eb5fd78d02ec7578d2dc73fd1bbef3019c3d0be1d5c765dc1347cc3",
    "resnet.py": "67647a726c4eb084650ec7d613b64be9c185977193ddb134dc4f49fc232b4134",
}
_PACKAGE = "UniNet_lib"
_IMPORT_LOCK = RLock()


@contextmanager
def _pinned_author_package(directory: Path):
    """Resolve original relative imports inside the verified bundle asset."""
    root = directory.resolve(strict=True)
    if {p.name for p in root.glob("*.py")} != _AUTHOR_FILES.keys():
        raise ValueError(f"Wrong UniNet author package file set: {root}")
    for name, expected in _AUTHOR_FILES.items():
        path = root / name
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"UniNet author source hash differs: {path}")
    with _IMPORT_LOCK:
        previous = {name: module for name, module in sys.modules.copy().items()
                    if name == _PACKAGE or name.startswith(_PACKAGE + ".")}
        for name in previous:
            del sys.modules[name]
        namespace = ModuleType(_PACKAGE)
        namespace.__spec__ = ModuleSpec(_PACKAGE, loader=None, is_package=True)
        namespace.__path__ = [str(root)]
        namespace.__spec__.submodule_search_locations = namespace.__path__
        sys.modules[_PACKAGE] = namespace
        try:
            yield
        finally:
            for name in tuple(sys.modules):
                if name == _PACKAGE or name.startswith(_PACKAGE + "."):
                    del sys.modules[name]
            sys.modules.update(previous)


@MODELS.register_module()
class UniNetSource1203DeployDetector(UniNetAuthorDetector):
    """Capture the author's neural graph while retaining native category scoring."""

    def __init__(self, author_package: str, category: str, task_checkpoint: str,
                 source_teacher_checkpoint: str) -> None:
        with _pinned_author_package(Path(author_package)):
            super().__init__(category=category, task_checkpoint=task_checkpoint,
                             source_teacher_checkpoint=source_teacher_checkpoint)
