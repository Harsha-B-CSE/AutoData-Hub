"""The browser buffers a WAV; only an explicit Run may process a recording."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from modules.voice import enhancer_sota
from modules.voice.audio_loader import encode_wav_bytes


@pytest.fixture
def model(monkeypatch):
    infer = Mock(side_effect=lambda audio: (
        -audio, {"model": "MossFormer2_SE_48K", "device": "cpu", "backend": "clearvoice"},
    ))
    monkeypatch.setattr(enhancer_sota, "enhance_waveform", infer)
    return infer


def _voice_app():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=60).run()
    return app.radio(key="modality_selector").set_value("voice").run()


def _clip(frequency):
    samples = 0.2 * np.sin(2 * np.pi * frequency * np.arange(4_800) / 48_000)
    return encode_wav_bytes(samples, 48_000)


def test_buffered_recording_and_upload_run_the_same_pipeline(model):
    app = _voice_app()
    clip = _clip(12_000)
    app.file_uploader(key="file_uploader_voice").upload("clip.wav", clip, "audio/wav").run()
    model.assert_not_called()
    app.button(key="voice_run_enhancement").click().run()
    assert not app.exception and not app.error and app.download_button
    file_output = app.session_state["voice_transform_result"].transformed_audio.copy()

    app.radio(key="voice_input_source").set_value("microphone").run()
    assert not app.download_button and not app.get("audio")
    recorder = app.audio_input(key="voice_recording")
    assert recorder.sample_rate == 48_000
    recorder.upload("clip.wav", clip).run()
    assert model.call_count == 1 and not app.success and not app.download_button
    assert len(app.get("audio")) == 1  # Only the new input preview exists.

    app.button(key="voice_run_enhancement").click().run()
    assert not app.exception and not app.error and app.download_button
    assert model.call_count == 2
    np.testing.assert_array_equal(model.call_args_list[0].args[0], model.call_args_list[1].args[0])
    result = app.session_state["voice_transform_result"]
    np.testing.assert_array_equal(result.transformed_audio, file_output)
    assert result.sample_rate == 48_000 and len(app.get("audio")) == 2

    app.audio_input(key="voice_recording").upload("clip.wav", _clip(700)).run()
    assert model.call_count == 2 and not app.success and not app.download_button
    assert len(app.get("audio")) == 1
    app.audio_input(key="voice_recording").clear().run()
    assert not app.get("audio") and not app.button and not app.download_button


def test_failed_retry_removes_preview_telemetry_and_export(model):
    app = _voice_app()
    app.radio(key="voice_input_source").set_value("microphone").run()
    app.audio_input(key="voice_recording").upload("clip.wav", _clip(440)).run()
    app.button(key="voice_run_enhancement").click().run()
    assert app.success and app.download_button and len(app.get("audio")) == 2

    model.side_effect = enhancer_sota.VoiceEnhancementError("checkpoint could not be loaded")
    app.button(key="voice_run_enhancement").click().run()
    for _ in range(2):
        assert not app.exception and any("checkpoint could not be loaded" in err.value for err in app.error)
        assert "voice_transform_result" not in app.session_state
        assert not app.success and not app.download_button and not app.dataframe
        assert len(app.get("audio")) == 1
        app.run()
    assert model.call_count == 2

    app.audio_input(key="voice_recording").upload("clip.wav", _clip(650)).run()
    assert not app.error and not app.success and not app.download_button
