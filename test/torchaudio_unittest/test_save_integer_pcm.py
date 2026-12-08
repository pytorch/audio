import sys
import types

import torch

from torchaudio._torchcodec import save_with_torchcodec


class _RecordingEncoder:
    seen = None

    def __init__(self, data, sample_rate):
        _RecordingEncoder.seen = data.detach().clone()
        self.sample_rate = sample_rate

    def to_file(self, uri, bit_rate=None):
        return None


def _install_fake_torchcodec(monkeypatch):
    encoders = types.ModuleType("torchcodec.encoders")
    encoders.AudioEncoder = _RecordingEncoder
    package = types.ModuleType("torchcodec")
    package.encoders = encoders
    monkeypatch.setitem(sys.modules, "torchcodec", package)
    monkeypatch.setitem(sys.modules, "torchcodec.encoders", encoders)


def test_save_scales_int16_pcm(monkeypatch, tmp_path):
    _install_fake_torchcodec(monkeypatch)
    pcm = torch.tensor([[-32768, -16384, 0, 16384, 32767]], dtype=torch.int16)
    save_with_torchcodec(tmp_path / "out.wav", pcm, 16000)
    expected = pcm.float() / 32767
    torch.testing.assert_close(_RecordingEncoder.seen, expected)


def test_save_leaves_float32_unchanged(monkeypatch, tmp_path):
    _install_fake_torchcodec(monkeypatch)
    waveform = torch.tensor([[-0.5, 0.25, 0.8]], dtype=torch.float32)
    save_with_torchcodec(tmp_path / "out.wav", waveform, 16000)
    torch.testing.assert_close(_RecordingEncoder.seen, waveform)
