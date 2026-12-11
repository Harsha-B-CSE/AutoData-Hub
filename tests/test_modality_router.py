"""Streamlit modality-router regression tests."""

from pathlib import Path
import io
import wave
import zipfile

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from app import detect_file_modality


def test_detect_file_modality_supported_extensions():
    for filename in (
        "data.csv",
        "data.xlsx",
        "data.parquet",
        "data.json",
        "data.tsv",
        "data.feather",
        "data.jsonl",
    ):
        assert detect_file_modality(filename) == "tabular"

    for filename in (
        "images.zip",
        "photo.png",
        "photo.jpg",
        "photo.jpeg",
        "photo.WEBP",
    ):
        assert detect_file_modality(filename) == "image"

    for filename in (
        "speech.wav",
        "speech.mp3",
        "speech.flac",
        "speech.ogg",
        "speech.M4A",
    ):
        assert detect_file_modality(filename) == "voice"

    assert detect_file_modality("unknown.bin") is None
    assert detect_file_modality("") is None


def test_modality_switch_isolates_image_and_tabular_session_state():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=60)
    modality = next(radio for radio in app.radio if radio.label == "Data Modality")
    assert modality.value == "tabular"

    modality.set_value("image").run(timeout=60)
    assert app.session_state["active_modality"] == "image"
    assert app.session_state["dataset_versions"] == {}

    image = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.circle(image, (16, 16), 10, (255, 255, 255), -1)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    image_uploader = next(
        uploader
        for uploader in app.get("file_uploader")
        if uploader.key == "file_uploader_image"
    )
    image_uploader.upload(
        "circle.png",
        buffer.tobytes(),
        "image/png",
    ).run(timeout=60)

    assert app.session_state["active_modality"] == "image"
    assert app.session_state["image_dataset"]["filename"] == "circle.png"
    assert app.session_state["dataset_versions"] == {}
    assert not any("Health Audit" in tab.label for tab in app.tabs)
    image_tabs = {tab.label for tab in app.tabs}
    assert {
        "🔍 Focus & Sharpness",
        "🚀 Dual-Tier Restoration",
        "📄 Export Studio",
    } <= image_tabs
    assert any(metric.label == "Laplacian Variance" for metric in app.metric)
    assert any("CPU Host Mode" in str(markdown.value) for markdown in app.markdown)

    next(
        button
        for button in app.button
        if button.label == "Run Restoration"
    ).click().run(timeout=60)
    assert "processed_image_bgr" in app.session_state
    next(
        button
        for button in app.button
        if button.label == "Prepare Resized Image"
    ).click().run(timeout=60)
    assert any(
        item.label == "Download Processed Image"
        for item in app.get("download_button")
    )

    next(
        radio for radio in app.radio if radio.label == "Processing Tier"
    ).set_value(
        "🚀 Tier-2: SOTA Deep Learning Models (ONNX/PyTorch)"
    ).run(timeout=60)
    neural_selector = next(
        selector
        for selector in app.selectbox
        if selector.label == "Neural Restoration Model"
    )
    option_text = "\n".join(neural_selector.options)
    for expected_model in (
        "4x UltraSharp V2 (Experimental, Non-Commercial)",
        "DAT Nomos8k (Community x4)",
        "RealPLKSR (4x, MIT)",
    ):
        assert expected_model in option_text
    neural_selector.set_value("NAFNet (Fast Denoise/Deblur)").run(timeout=60)
    next(
        button for button in app.button if button.label == "Run Restoration"
    ).click().run(timeout=60)
    neural_metadata = app.session_state["image_restoration_metadata"]
    assert neural_metadata["status"] in {"success", "fallback"}
    if neural_metadata["status"] == "success":
        assert neural_metadata["runtime"] == "onnxruntime"
    else:
        assert neural_metadata["fallback_reason"] == "weights_missing"
        assert neural_metadata["runtime"] == "opencv_fallback"

    next(
        radio for radio in app.radio if radio.label == "Data Modality"
    ).set_value("tabular").run(timeout=60)
    assert app.session_state["active_modality"] == "tabular"
    assert app.session_state["image_dataset"] is None

    tabular_uploader = next(
        uploader
        for uploader in app.get("file_uploader")
        if uploader.key == "file_uploader_tabular"
    )
    tabular_uploader.upload(
        "records.csv",
        b"id,value\n1,10\n2,20\n",
        "text/csv",
    ).run(timeout=60)

    assert app.session_state["active_modality"] == "tabular"
    assert "v0_raw" in app.session_state["dataset_versions"]
    expected_tabs = {
        "🏥 1. Health Audit",
        "🔒 2. Privacy Firewall",
        "⚙️ 3. Imputation",
        "🔍 4. Anomaly Ensemble",
        "📤 5. Export",
    }
    assert expected_tabs <= {tab.label for tab in app.tabs}


def test_zip_image_dataset_preview_counts_supported_images():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        archive.writestr("first.png", buffer.tobytes())
        archive.writestr("nested/second.png", buffer.tobytes())
        archive.writestr("notes.txt", "not an image")

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=60)
    next(
        radio for radio in app.radio if radio.label == "Data Modality"
    ).set_value("image").run(timeout=60)
    uploader = next(
        item
        for item in app.get("file_uploader")
        if item.key == "file_uploader_image"
    )
    uploader.upload(
        "images.zip",
        archive_buffer.getvalue(),
        "application/zip",
    ).run(timeout=60)

    assert not app.exception
    assert app.session_state["image_dataset"]["extension"] == "zip"
    image_count = next(
        metric for metric in app.metric if metric.label == "Images"
    )
    assert int(image_count.value) == 2
    next(
        button for button in app.button if button.label == "Build ZIP Export"
    ).click().run(timeout=60)
    assert any(
        item.label == "Download Processed ZIP"
        for item in app.get("download_button")
    )


def test_voice_workspace_enhances_and_prepares_24bit_wav(monkeypatch):
    from unittest.mock import Mock

    from streamlit.runtime.media_file_manager import MediaFileManager
    from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage

    from modules.voice.audio_loader import encode_wav_bytes, load_audio_with_metadata
    from modules.voice.booster import calculate_true_peak_dbfs

    model = Mock(side_effect=lambda audio: (-audio, {
        "model": "MossFormer2_SE_48K", "device": "cpu", "backend": "clearvoice",
    }))
    monkeypatch.setattr("modules.voice.enhancer_sota.enhance_waveform", model)
    storage = MemoryMediaFileStorage("/mock/media")
    manager = MediaFileManager(storage)
    monkeypatch.setattr("streamlit.testing.v1.app_test.MediaFileManager", lambda _: manager)

    sample_rate = 44_100
    times = np.arange(4_410) / sample_rate
    stereo = 0.3 * np.column_stack((np.sin(2 * np.pi * 440 * times), np.sin(2 * np.pi * 12_000 * times)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(np.round(stereo * 32767.0).astype("<i2").tobytes())

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=60).run()
    app.radio(key="modality_selector").set_value("voice").run()
    app.file_uploader(key="file_uploader_voice").upload("speech.wav", buffer.getvalue(), "audio/wav").run()
    assert not app.exception and not app.error and not app.success and not app.download_button
    model.assert_not_called()

    app.button(key="voice_run_enhancement").click().run()
    assert not app.exception and not app.error
    assert any("MossFormer2_SE_48K" in status.value for status in app.success)
    model.assert_called_once()
    model_input, = model.call_args.args
    assert model_input.shape == (4_800,)
    assert abs(np.fft.rfft(model_input)[1_200]) / model_input.size > 0.05  # 12 kHz survives ingress.
    result = app.session_state["voice_transform_result"]
    assert result.sample_rate == 48_000 and result.transformed_audio.shape == model_input.shape
    assert app.selectbox(key="voice_export_sample_rate").value == result.sample_rate
    assert list(app.dataframe[0].value["Signal"]) == ["Input", "Enhanced"]

    def download():
        button = app.download_button(key="voice_download_audio")
        file = storage.get_file(button.proto.url.rsplit("/", 1)[-1])
        assert (file.filename, file.mimetype) == ("speech_enhanced.wav", "audio/wav")
        return file.content

    app.selectbox(key="voice_export_format").set_value("WAV (24-bit PCM)").run()
    assert download() == encode_wav_bytes(result.transformed_audio, 48_000, bit_depth=24)
    app.selectbox(key="voice_export_sample_rate").set_value(16_000).run()
    exported = load_audio_with_metadata(download(), target_sr=16_000)
    assert exported.source_sample_rate == 16_000 and exported.waveform.shape == (1_600,)
    assert calculate_true_peak_dbfs(exported.waveform, 16_000) <= -1.0
    model.assert_called_once()

    app.file_uploader(key="file_uploader_voice").upload("speech.wav", b"bad RIFF", "audio/wav").run()
    assert not app.exception and any("Audio validation failed" in err.value for err in app.error)
    assert not app.success and not app.download_button and not app.get("audio")
    assert "voice_transform_result" not in app.session_state
