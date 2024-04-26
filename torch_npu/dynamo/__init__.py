import os
import sys
import warnings
import importlib

from torch._dynamo import register_backend as _register_backend
from torch._dynamo.backends.registry import _BACKENDS
from torch.library import Library, impl


_global_npu_backend = None
__all__ = []


class _LazyException:
    def __init__(self, e):
        self._e = e

    def __getattr__(self, name):
        raise self._e

    def __call__(self, *args, **kwargs):
        raise self._e


def _eager_npu_backend(gm, *args, **kwargs):
    return gm


def _get_global_npu_backend():
    global _global_npu_backend
    if _global_npu_backend is not None:
        return _global_npu_backend
    if 'torchair' not in sys.modules:
        raise AssertionError("try to compile model using backend 'npu' without torchair")
    torchair = sys.modules['torchair']
    if isinstance(torchair, _LazyException):
        return torchair
    _global_npu_backend = torchair.get_npu_backend()
    return _global_npu_backend


def _get_default_backend():
    if not os.path.exists(os.path.join(os.path.dirname(__file__), 'torchair')):
        warnings.warn(
            "Register eager implementation for the 'npu' backend of dynamo, "
            "as torch_npu was not compiled with torchair.")
        return _eager_npu_backend

    def _lazy_exec(*args, **kwargs):
        return _get_global_npu_backend()(*args, **kwargs)

    try:
        sys.path.insert(0, os.path.dirname(__file__))
        importlib.import_module("torchair")
        return _lazy_exec
    except Exception as e:
        sys.modules['torchair'] = _LazyException(e)
        return _LazyException(e)
    finally:
        del sys.path[0]


_global_backend = _get_default_backend()


def _register_npu_backend(backend):
    if 'npu' in _BACKENDS.keys():
        del _BACKENDS['npu']
    _register_backend(backend, 'npu')


_register_npu_backend(_global_backend)
