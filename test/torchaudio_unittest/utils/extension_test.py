import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from torchaudio._extension import utils


class TestLoadLib(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lib_dir = Path(directory.name)
        self.lib_path = self.lib_dir / ("_torchaudio.pyd" if os.name == "nt" else "_torchaudio.so")
        patcher = patch.object(utils, "_LIB_DIR", self.lib_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_missing_cuda_runtime(self):
        self.lib_path.touch()
        missing_cuda = OSError("libcudart.so.13: cannot open shared object file: No such file or directory")
        wrapped = OSError(f"Could not load this library: {self.lib_path}")
        wrapped.__cause__ = missing_cuda

        for error in (missing_cuda, wrapped):
            with self.subTest(error=error), patch.object(utils.torch.ops, "load_library", side_effect=error):
                with self.assertRaisesRegex(OSError, "CPU-only TorchAudio wheel") as cm:
                    utils._load_lib("_torchaudio")
                self.assertIs(cm.exception.__cause__, error)

    def test_unrelated_load_error(self):
        self.lib_path.touch()
        error = OSError(f"Could not load this library: {self.lib_path}")
        error.__cause__ = OSError("libexample.so: cannot open shared object file: No such file or directory")
        with patch.object(utils.torch.ops, "load_library", side_effect=error):
            with self.assertRaises(OSError) as cm:
                utils._load_lib("_torchaudio")
        self.assertIs(cm.exception, error)

    def test_library_found(self):
        self.lib_path.touch()
        with patch.object(utils.torch.ops, "load_library") as load_library:
            self.assertTrue(utils._load_lib("_torchaudio"))
        load_library.assert_called_once_with(self.lib_path)

    def test_library_not_found(self):
        with patch.object(utils.torch.ops, "load_library") as load_library:
            self.assertFalse(utils._load_lib("_torchaudio"))
        load_library.assert_not_called()
