"""Exercise video processing, player-bound downloads and isolation from Tab 5."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import av
import cv2
import numpy as np
import pandas as pd
import pytest
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.runtime.media_file_storage import MediaFileStorageError
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"
MP4 = "video_processed_1080p.mp4"
ZIP = "video_frames_archive.zip"
MP4_BUTTON = "dl_video_mp4_in_tab"
ZIP_BUTTON = "dl_video_zip_in_tab"
MIME = {".mp4": "video/mp4", ".zip": "application/zip"}


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_BASE_DIR", str(root))
    from core.dataset_manager import DatasetManager
    from modules.video.artifacts import storage_root

    assert storage_root() == root  # Fail before Run can publish outside the test.
    tables = DatasetManager(tmp_path / "scratch", tmp_path / "output")
    monkeypatch.setattr("ui.tabs.tab_export.DatasetManager", lambda: tables)
    return root / "out"


@pytest.fixture
def media(monkeypatch):
    # AppTest discards its runtime after each run. Retain the real callback registry
    # and media store so we can request the files the widgets would actually serve.
    storage = MemoryMediaFileStorage("/mock/media")
    manager = MediaFileManager(storage)
    monkeypatch.setattr("streamlit.testing.v1.app_test.MediaFileManager", lambda _: manager)
    return manager, storage


@pytest.fixture(scope="module")
def clip():
    buffer = BytesIO()
    with av.open(buffer, mode="w", format="mp4") as movie:
        stream = movie.add_stream("mpeg4", rate=12)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(5):
            color = (35, 75, 145) if index < 2 else (160, 65, 35)
            pixels = np.full((48, 64, 3), color, dtype=np.uint8)
            pixels[8:32, 8 * index:8 * index + 12] = (190, 145, 40)
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")))
        movie.mux(stream.encode())
    return buffer.getvalue()


def _upload(content):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.radio(key="modality_selector").set_value("video").run()
    app.file_uploader(key="file_uploader_video").upload("color-bars.mp4", content, "video/mp4").run()
    assert not app.exception and app.session_state["video_dataset"]["filename"] == "color-bars.mp4"
    return app


def _tab(app, suffix):
    assert not app.exception
    tab, = (tab for tab in app.tabs if tab.label.endswith(suffix))
    return tab


def _download(tab, key, path, media):
    manager, storage = media
    button = tab.download_button(key=key)
    assert not button.disabled and button.proto.deferred_file_id
    url = manager.execute_deferred(button.proto.deferred_file_id)
    file = storage.get_file(url.rsplit("/", 1)[-1])
    assert (file.filename, file.mimetype) == (path.name, MIME[path.suffix.lower()])
    assert file.content == path.read_bytes()
    return file.content


def _check_archive(payload, result):
    names = [f"frames/frame_{i:04d}.png" for i in (0, 2, 4)]
    with ZipFile(BytesIO(payload)) as archive:
        assert sorted(archive.namelist()) == sorted(["video_telemetry_manifest.json", *names])
        manifest = json.loads(archive.read("video_telemetry_manifest.json"))
        assert (manifest["source_name"], manifest["status"]) == ("color-bars.mp4", "success")
        assert manifest["audit_log"] == result.audit_log
        assert manifest["actions"] == [action.to_dict() for action in result.applied_actions]
        metrics = manifest["metrics"]
        assert (metrics["width"], metrics["height"]) == (64, 48)
        assert (metrics["fps"], metrics["reported_frame_count"]) == (12, 5)
        assert (metrics["sample_every_n_frames"], metrics["keyframe_count"]) == (2, 3)
        assert metrics["scene_cut_indices"] == [2]  # Original frame number, not the sample offset.
        assert sum(metrics[k] for k in ("sharp_frames", "motion_blur_frames", "defocus_blur_frames")) == 3
        assert np.isfinite(metrics["mean_flow_magnitude"])
        for name, expected in zip(names, result.transformed_frames, strict=True):
            decoded = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded, expected)


def test_video_pipeline_serves_the_processed_pair_directly_below_its_player(out_dir, clip, media, monkeypatch):
    from modules.video import video_encoder

    encode = Mock(wraps=video_encoder.encode_processed_video)
    monkeypatch.setattr(video_encoder, "encode_processed_video", encode)
    app = _upload(clip)
    app.number_input(key="video_stride").set_value(2).run()
    encode.assert_not_called()
    assert not list(out_dir.glob("*.mp4")) and not list(out_dir.glob("*.zip"))
    app.button(key="video_run_pipeline").click().run()
    assert not app.error, [error.value for error in app.error]
    studio = _tab(app, "Export Studio")
    mp4, archive = (app.session_state[key] for key in ("video_output_path", "video_zip_path"))
    assert (mp4, archive) == (out_dir / MP4, out_dir / ZIP)
    mtimes = (mp4.stat().st_mtime_ns, archive.stat().st_mtime_ns)

    video = _download(studio, MP4_BUTTON, mp4, media)
    frames = _download(studio, ZIP_BUTTON, archive, media)
    player, = studio.get("video")
    children = list(studio.children.values())
    index = next(i for i, element in enumerate(children) if element.type == "video")
    assert "Download Enhanced Media Artifacts" in children[index + 1].value
    assert [b.key for b in children[index + 2].get("download_button")] == [MP4_BUTTON, ZIP_BUTTON]
    playback = media[1].get_file(player.proto.url.rsplit("/", 1)[-1])
    assert (playback.mimetype, playback.content) == ("video/mp4", video)
    with av.open(BytesIO(video)) as movie:
        assert "mp4" in movie.format.name.split(",")
        track, = movie.streams.video
        assert (track.width, track.height) == (1920, 1080)
        assert sum(1 for _ in movie.decode(track)) == 5  # Full source, not just three keyframes.
    _check_archive(frames, app.session_state["video_transform_result"])

    app.slider(key="video_color_inspect_idx").set_value(1).run()
    studio = _tab(app, "Export Studio")
    assert _download(studio, MP4_BUTTON, mp4, media) == video
    assert _download(studio, ZIP_BUTTON, archive, media) == frames
    assert (mp4.stat().st_mtime_ns, archive.stat().st_mtime_ns) == mtimes

    # A file can disappear after rendering but before the browser requests it.
    for withdrawn, key in ((archive, ZIP_BUTTON), (mp4, MP4_BUTTON)):
        clicked = studio.download_button(key=key).proto.deferred_file_id
        parked = withdrawn.rename(out_dir.parent / withdrawn.name)
        with pytest.raises(MediaFileStorageError):
            media[0].execute_deferred(clicked)
        studio = _tab(app.run(), "Export Studio")
        keys = {b.key for b in studio.download_button}
        assert key not in keys
        if withdrawn == mp4:
            assert not studio.get("video") and ZIP_BUTTON not in keys
            assert not any("Download Enhanced Media Artifacts" in element.value for element in studio.markdown)
            assert any("video" in w.value.lower() or "mp4" in w.value.lower() for w in studio.warning)
        else:
            assert studio.get("video") and _download(studio, MP4_BUTTON, mp4, media) == video
        parked.rename(withdrawn)

    app.radio(key="modality_selector").set_value("tabular").run()
    assert not app.exception and not app.session_state["dataset_versions"]
    assert not any(tab.label.endswith("5. Export") for tab in app.tabs)
    assert not app.get("video") and not app.download_button
    assert all(key not in app.session_state for key in ("video_output_path", "video_zip_path", "video_artifact_signatures"))
    assert mp4.read_bytes() == video and archive.read_bytes() == frames
    encode.assert_called_once()


@pytest.mark.parametrize("failure", ["decode", "publish"])
def test_failure_never_registers_or_serves_stale_outputs(out_dir, clip, monkeypatch, failure):
    from modules.video import video_encoder

    # These belong to an earlier publication in the shared export directory,
    # not to the uploaded source in this fresh session.
    out_dir.mkdir(parents=True)
    old_video, old_zip = out_dir / MP4, out_dir / ZIP
    old_video.write_bytes(clip)
    with ZipFile(old_zip, "w") as archive:
        archive.writestr("previous-run.txt", "older publication")
    original_zip = old_zip.read_bytes()

    encode = Mock(side_effect=OSError("encoder unavailable"))
    monkeypatch.setattr(video_encoder, "encode_processed_video", encode)
    app = _upload(b"not a video" if failure == "decode" else clip)
    app.session_state["video_output_path"] = old_video
    app.session_state["video_zip_path"] = old_zip
    app.button(key="video_run_pipeline").click().run()
    assert not app.exception and (app.error or app.warning)
    if failure == "decode":
        encode.assert_not_called()
    else:
        encode.assert_called_once()
    assert not app.get("video")
    assert not {b.key for b in app.download_button if not b.disabled} & {MP4_BUTTON, ZIP_BUTTON}
    for key in ("video_output_path", "video_zip_path"):
        assert key not in app.session_state or app.session_state[key] is None
    assert old_video.read_bytes() == clip and old_zip.read_bytes() == original_zip


@pytest.mark.parametrize("has_table", [False, True], ids=["landing", "tabular-export"])
def test_tabular_workspace_never_inspects_or_offers_video_artifacts(out_dir, clip, has_table, monkeypatch):
    from modules.video import artifacts

    out_dir.mkdir(parents=True)
    (out_dir / MP4).write_bytes(clip)
    with ZipFile(out_dir / ZIP, "w") as archive:
        archive.writestr("sample.txt", "video frames")
    no_lookup = Mock(side_effect=AssertionError("Tabular attempted to inspect published media"))
    monkeypatch.setattr(artifacts, "media_snapshots", no_lookup)
    monkeypatch.setattr(artifacts, "list_media_artifacts", no_lookup)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["video_output_path"], app.session_state["video_zip_path"] = out_dir / MP4, out_dir / ZIP
    if has_table:
        app.session_state["dataset_versions"] = {"v0_raw": pd.DataFrame({"value": [7]})}
    app.run()
    assert not app.exception and not app.get("video")
    no_lookup.assert_not_called()
    if not has_table:
        assert not any(t.label.endswith("5. Export") for t in app.tabs) and not app.download_button
        return

    tab = _tab(app, "5. Export")
    assert {b.key for b in tab.download_button} == {"download_csv", "download_excel", "download_parquet"}
    assert tab.button(key="btn_generate_pdf") and tab.button(key="btn_force_gen_script")
    ledger, log = list(tab.children.values())[-1].children.values()
    assert any("Action Queue" in el.value for el in ledger.markdown)
    assert any("Combined Audit Log" in el.value for el in log.markdown)
