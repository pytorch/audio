"""Module to implement logics used for initializing extensions.

The implementations here should be stateless.
They should not depend on external state.
Anything that depends on external state should happen in __init__.py
"""
import logging
import os
import types
import warnings
from pathlib import Path

import torch

_LG = logging.getLogger(__name__)
_LIB_DIR = Path(__file__).parent.parent / "lib"


def _load_lib(lib: str) -> bool:
    """Load extension module.

    Note:
        In case `torchaudio` is deployed with `pex` format, the library file
        is not in a standard location.
        In this case, we expect that `libtorchaudio` is available somewhere
        in the search path of dynamic loading mechanism, so that importing
        `_torchaudio` will have library loader find and load `libtorchaudio`.
        This is the reason why the function should not raising an error when the library
        file is not found.

    Returns:
        bool:
            True if the library file is found AND the library loaded without failure.
            False if the library file is not found (like in the case where torchaudio
            is deployed with pex format, thus the shared library file is
            in a non-standard location.).
            If the library file is found but there is an issue loading the library,
            (such as missing dependency) then this function raises an exception.

    Raises:
        Exception:
            If the library file is found, but there is an issue loading the library file,
            (when underlying `ctypes.CDLL` throws an exception), this function raises
            an exception instead of returning bool.
            The expected case is `OSError` thrown by `ctypes.CDLL` when a dynamic dependency
            is not found.
            This behavior was chosen because the expected failure case is not recoverable.
            If a dependency is missing, then users have to install it. When the CUDA runtime
            is missing, include guidance on selecting an appropriate TorchAudio build.
    """
    suffix = ".pyd" if os.name == "nt" else ".so"
    paths = list(_LIB_DIR.glob(f"{lib}*{suffix}"))
    if not paths:
        return False
    if len(paths) > 1:
        warnings.warn(f"Expected a single file path to {lib}, got {paths=}")
    try:
        torch.ops.load_library(paths[0])
    except OSError as error:
        # PyTorch wraps the underlying dynamic loader error as the cause.
        message = str(error.__cause__ or error)
        if "libcudart.so" not in message or "No such file or directory" not in message:
            raise
        raise OSError(
            f"{error}\nTorchAudio could not find the CUDA runtime library. "
            "If you are using CPU or a non-CUDA accelerator, install the CPU-only TorchAudio wheel "
            "compatible with your PyTorch installation. Otherwise, install compatible CUDA-enabled builds. "
            "See https://pytorch.org/audio/main/installation.html."
        ) from error
    return True


class _LazyImporter(types.ModuleType):
    """Lazily import module/extension."""

    def __init__(self, name, import_func):
        super().__init__(name)
        self.import_func = import_func
        self.module = None

    # Note:
    # Python caches what was retrieved with `__getattr__`, so this method will not be
    # called again for the same item.
    def __getattr__(self, item):
        self._import_once()
        return getattr(self.module, item)

    def __repr__(self):
        if self.module is None:
            return f"<module '{self.__module__}.{self.__class__.__name__}(\"{self.name}\")'>"
        return repr(self.module)

    def __dir__(self):
        self._import_once()
        return dir(self.module)

    def _import_once(self):
        if self.module is None:
            self.module = self.import_func()
            # Note:
            # By attaching the module attributes to self,
            # module attributes are directly accessible.
            # This allows to avoid calling __getattr__ for every attribute access.
            self.__dict__.update(self.module.__dict__)

    def is_available(self):
        try:
            self._import_once()
        except Exception:
            return False
        return True


def _init_dll_path():
    # On Windows Python-3.8+ has `os.add_dll_directory` call,
    # which is called to configure dll search path.
    # To find cuda related dlls we need to make sure the
    # conda environment/bin path is configured Please take a look:
    # https://stackoverflow.com/questions/59330863/cant-import-dll-module-in-python
    # Please note: if some path can't be added using add_dll_directory we simply ignore this path
    for path in os.environ.get("PATH", "").split(";"):
        if os.path.exists(path):
            try:
                os.add_dll_directory(path)
            except Exception:
                pass


def _check_cuda_version():
    version = torch.ops._torchaudio.cuda_version()
    if version is not None and torch.version.cuda is not None:
        # The CUDA_VERSION macro is 1000 * major + 10 * minor.
        ta_major, ta_minor = divmod(version // 10, 100)
        t_major, t_minor = (int(v) for v in torch.version.cuda.split(".")[:2])
        if ta_major != t_major:
            raise RuntimeError(
                "Detected that PyTorch and TorchAudio were compiled with different CUDA major versions. "
                f"PyTorch has CUDA version {t_major}.{t_minor} whereas TorchAudio has CUDA version "
                f"{ta_major}.{ta_minor}. "
                "Please install the TorchAudio version that matches your PyTorch version."
            )
    return version
