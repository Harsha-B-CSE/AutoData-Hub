"""Video publication and discovery, using disposable storage and a fixture encoder."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import stat
import sys
from threading import Event
from types import ModuleType, SimpleNamespace
import zipfile

import cv2
import numpy as np
import pytest

from core.schema_inference import ExecutionStatus, ModuleResult, TransformationAction
from modules.video import artifacts, ExtractedKeyframe, VideoTransformResult


VIDEO = "video_processed_1080p.mp4"
ARCHIVE = "video_frames_archive.zip"
MANIFEST = "video_telemetry_manifest.json"


@pytest.fixture(autouse=True)
def store(monkeypatch, tmp_path):
    root = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_BASE_DIR", str(root))
    return root


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "clip.avi"
    path.write_bytes(b"fixture source")
    return path


@pytest.fixture
def result():
    samples = [ExtractedKeyframe(i, i / 25, np.zeros((8, 12, 3), np.uint8)) for i in (0, 5, 15000)]
    frames = [np.full_like(sample.image_bgr, (20, 40 + j, 90)) for j, sample in enumerate(samples)]
    metrics = {
        "sampling_complete": True, "sampling_stop_reason": "end_of_stream", "keyframe_count": len(samples),
        "source_buffer_bytes": 128, "retained_original_bytes": sum(s.image_bgr.nbytes for s in samples),
        "retained_output_bytes": sum(f.nbytes for f in frames), "memory_budget_bytes": 1024 * 1024,
    }
    return VideoTransformResult(
        status=ExecutionStatus.SUCCESS, transformed_frames=frames, audit_log=["sampled and graded"],
        applied_actions=[TransformationAction(1, "video", "grade", [], {"preset": "Custom"})],
        module_result=ModuleResult.success("video_processing", "test", metrics, {"keyframes": samples}),
    )


@pytest.fixture
def encoder(monkeypatch, store):
    def encode(source_path, destination, result):
        assert destination.parent.parent == store / "scratch" and not destination.exists()
        destination.write_bytes(b"fixture movie: " + source_path.read_bytes())

    module = ModuleType("modules.video.video_encoder")
    module.encode_processed_video = encode
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_root_is_dynamic_and_discovery_never_creates_directories(tmp_path, monkeypatch):
    assert artifacts._DEFAULT_ROOT == Path(__file__).resolve().parents[1] / "storage"
    monkeypatch.setattr(artifacts, "_DEFAULT_ROOT", tmp_path / "default")
    monkeypatch.delenv("STORAGE_BASE_DIR")
    assert artifacts.storage_root() == tmp_path / "default"
    monkeypatch.chdir(tmp_path)
    for name in ("first", "other/storage"):
        monkeypatch.setenv("STORAGE_BASE_DIR", name)
        assert artifacts.storage_root() == tmp_path / name
        assert artifacts.list_media_artifacts() == []
    assert not list(tmp_path.iterdir())


def test_discovery_lists_only_visible_regular_top_level_media(store, monkeypatch):
    out = store / "out"
    for stem in ("raw", "scratch", "out/nested.zip"):
        (store / stem).mkdir(parents=True)
        (store / stem / "private.mp4").write_bytes(b"not public")
    for name in ("Z.MP4", "beta.ZIP", "Alpha.mp4", ".pending.zip", "notes.txt", "incomplete.mp4.tmp",
                 "hidden.zip", "redirect.mp4", "junction.zip"):
        (out / name).write_bytes(b"fixture")
    (out / "empty.mp4").touch()
    lstat = Path.lstat
    flags = {
        "hidden.zip": (stat.S_IFREG, stat.FILE_ATTRIBUTE_HIDDEN),
        "redirect.mp4": (stat.S_IFLNK, 0),
        "junction.zip": (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT),
    }

    def attributes(path):
        if path.parent == out and path.name in flags:
            mode, bits = flags[path.name]
            return SimpleNamespace(st_mode=mode, st_file_attributes=bits, st_size=7)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", attributes)
    expected = [out / name for name in ("Alpha.mp4", "beta.ZIP", "Z.MP4")]
    snapshots = artifacts.media_snapshots()
    assert artifacts.list_media_artifacts() == list(snapshots) == expected
    assert snapshots == {path: artifacts.file_signature(path.lstat()) for path in expected}


def test_archive_streams_manifest_and_exact_processed_pixels_one_at_a_time(result, monkeypatch):
    manifest = artifacts.manifest_bytes(result, "clip.avi")
    assert json.loads(manifest) == {
        "source_name": "clip.avi", "status": "success", "metrics": result.module_result.metrics,
        "audit_log": result.audit_log, "actions": [a.to_dict() for a in result.applied_actions],
    }
    events = []
    encode, write = cv2.imencode, zipfile.ZipFile.writestr

    def encode_next(ext, frame):
        events.append("encode")
        return encode(ext, frame)

    def write_member(archive, name, data):
        events.append(name)
        return write(archive, name, data)

    monkeypatch.setattr(cv2, "imencode", encode_next)
    monkeypatch.setattr(zipfile.ZipFile, "writestr", write_member)
    buf = io.BytesIO(b"old contents" * 2048)
    artifacts.write_frame_archive(result, manifest, buf)
    names = ["frames/frame_0000.png", "frames/frame_0005.png", "frames/frame_15000.png"]
    assert events == [MANIFEST, "encode", names[0], "encode", names[1], "encode", names[2]]
    assert buf.tell() == len(buf.getbuffer())
    with zipfile.ZipFile(buf) as archive:
        assert archive.namelist() == [MANIFEST, *names] and archive.read(MANIFEST) == manifest
        assert all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist())
        for name, expected in zip(names, result.transformed_frames, strict=True):
            png = np.frombuffer(archive.read(name), np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), expected)


def test_archive_budget_counts_the_finished_zip_including_its_directory(result, tmp_path):
    path = tmp_path / "diagnostics.zip"
    manifest = artifacts.manifest_bytes(result, "clip.avi")
    artifacts.write_frame_archive(result, manifest, path)
    metrics = result.module_result.metrics
    retained = sum(metrics[k] for k in ("source_buffer_bytes", "retained_original_bytes", "retained_output_bytes"))
    metrics["memory_budget_bytes"] = retained + path.stat().st_size
    artifacts.write_frame_archive(result, manifest, io.BytesIO())
    metrics["memory_budget_bytes"] -= 1
    with pytest.raises(ValueError, match="remaining working memory budget"):
        artifacts.write_frame_archive(result, manifest, io.BytesIO())


@pytest.mark.parametrize("reason", ["end_of_stream", "max_keyframes", "memory_budget"])
def test_publish_a_matched_pair_and_record_its_identity(store, source, result, encoder, reason):
    if reason != "end_of_stream":
        result.status = result.module_result.status = ExecutionStatus.PARTIAL
        result.module_result.metrics.update(sampling_stop_reason=reason, sampling_complete=False)
    video, archive = artifacts.publish_video_artifacts(source, result, "selected clip.avi")
    assert (video, archive) == (store / "out" / VIDEO, store / "out" / ARCHIVE)
    assert video.is_absolute() and archive.is_absolute()
    assert artifacts.list_media_artifacts() == [archive, video]
    assert video.read_bytes() == b"fixture movie: fixture source"
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.read(MANIFEST) == artifacts.manifest_bytes(result, "selected clip.avi")
    for path in (video, archive):
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
        assert result.metadata["video_artifact_signatures"][path.name] == (
            info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
        ) == artifacts.file_signature(path.lstat())
    assert not list((store / "scratch").iterdir())


@pytest.mark.parametrize("status,reason,complete", [
    (ExecutionStatus.FAILED, "end_of_stream", True),
    (ExecutionStatus.PARTIAL, "decode_error", False),
    (ExecutionStatus.PARTIAL, "early_end_of_stream", False),
    (ExecutionStatus.PARTIAL, "other", False),
    (ExecutionStatus.SUCCESS, "end_of_stream", False),
])
def test_unfinished_decode_is_not_published(store, source, result, status, reason, complete):
    result.status = result.module_result.status = status
    result.module_result.metrics.update(sampling_stop_reason=reason, sampling_complete=complete)
    with pytest.raises(ValueError, match="Cannot publish"):
        artifacts.publish_video_artifacts(source, result, source.name)
    assert not store.exists() and not result.metadata


def test_refuse_staging_on_another_filesystem(store, source, result, encoder, monkeypatch):
    out, scratch = store / "out", store / "scratch"
    out.mkdir(parents=True)
    scratch.mkdir()
    lstat = Path.lstat

    def directory_info(path):
        info = lstat(path)
        if path == scratch:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_dev=info.st_dev + 1)
        return info

    monkeypatch.setattr(Path, "lstat", directory_info)
    monkeypatch.setattr(encoder, "encode_processed_video", lambda *_: pytest.fail("cross-device stage admitted"))
    with pytest.raises(ValueError, match="same filesystem"):
        artifacts.publish_video_artifacts(source, result, source.name)
    assert not list(out.iterdir()) and not list(scratch.iterdir())


@pytest.mark.parametrize("prior", [False, True], ids=["initial", "previous-pair"])
@pytest.mark.parametrize("fault", ["encode", "write-zip", "empty-movie", "replace-movie", "replace-zip"])
def test_failure_preserves_previous_pair_and_cleans_only_private_staging(
    store, source, result, encoder, monkeypatch, prior, fault,
):
    expected = {}
    if prior:
        for path in artifacts.publish_video_artifacts(source, result, "previous.avi"):
            expected[path] = (path.read_bytes(), artifacts.file_signature(path.lstat()))
    signatures = deepcopy(result.metadata)
    scratch = store / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "other-run.txt").touch()
    source.write_bytes(b"new source")

    def interrupt(destination):
        destination.write_bytes(b"unfinished staged bytes")
        raise OSError("injected fault")

    if fault == "encode":
        monkeypatch.setattr(encoder, "encode_processed_video", lambda src, dst, run: interrupt(dst))
    elif fault == "write-zip":
        monkeypatch.setattr(artifacts, "write_frame_archive", lambda run, manifest, dst: interrupt(dst))
    elif fault == "empty-movie":
        monkeypatch.setattr(encoder, "encode_processed_video", lambda src, dst, run: dst.touch())
    else:
        fail_at = VIDEO if fault == "replace-movie" else ARCHIVE
        replace = os.replace

        def refuse(staged, destination):
            if destination.name == fail_at and destination.parent == store / "out":
                assert staged.parent.parent == scratch
                if fault == "replace-zip":
                    assert (destination.parent / VIDEO).read_bytes() == b"fixture movie: new source"
                raise PermissionError("injected fault")
            return replace(staged, destination)

        monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises((OSError, ValueError), match="injected fault|empty"):
        artifacts.publish_video_artifacts(source, result, "new.avi")
    assert {p: (p.read_bytes(), artifacts.file_signature(p.lstat())) for p in (store / "out").iterdir()} == expected
    assert result.metadata == signatures
    assert list(scratch.iterdir()) == [scratch / "other-run.txt"]


def test_rollback_preserves_file_identity_on_filesystems_without_hard_links(store, source, result, encoder, monkeypatch):
    video, archive = artifacts.publish_video_artifacts(source, result, source.name)
    previous = {p: (artifacts.file_signature(p.lstat()), p.read_bytes()) for p in (video, archive)}
    replace = os.replace

    def no_links(*_):
        raise OSError("hard links unavailable")

    def no_zip(staged, destination):
        if destination == archive:
            raise PermissionError("ZIP busy")
        return replace(staged, destination)

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(os, "replace", no_zip)
    source.write_bytes(b"another clip")
    with pytest.raises(PermissionError, match="ZIP busy"):
        artifacts.publish_video_artifacts(source, result, "new.avi")
    assert {p: (artifacts.file_signature(p.lstat()), p.read_bytes()) for p in (video, archive)} == previous
    assert not list((store / "scratch").iterdir())


@pytest.mark.parametrize("restore_denied", [False, True])
def test_repeated_filesystem_faults_do_not_discard_the_previous_movie(
    store, source, result, encoder, monkeypatch, restore_denied,
):
    video, archive = artifacts.publish_video_artifacts(source, result, "previous.avi")
    old_video, old_archive = video.read_bytes(), archive.read_bytes()
    scratch = store / "scratch"
    source.write_bytes(b"another clip")
    replace, rename = os.replace, Path.rename

    def no_more_replaces(staged, destination):
        if destination == archive or (destination == video and staged.parent == scratch):
            raise PermissionError("replace unavailable")
        return replace(staged, destination)

    def maybe_deny_restore(path, destination):
        if restore_denied and path.parent == scratch and destination == video:
            raise PermissionError("output directory unavailable")
        return rename(path, destination)

    monkeypatch.setattr(os, "replace", no_more_replaces)
    monkeypatch.setattr(Path, "rename", maybe_deny_restore)
    with pytest.raises(OSError) as error:
        artifacts.publish_video_artifacts(source, result, "new.avi")
    assert archive.read_bytes() == old_archive
    if restore_denied:
        recovery, = scratch.iterdir()
        assert str(recovery) in str(error.value) and recovery.read_bytes() == old_video
    else:
        assert not list(scratch.iterdir()) and video.read_bytes() == old_video


@pytest.mark.parametrize("name", [".", "out", "scratch", f"out/{VIDEO}", f"out/{ARCHIVE}"])
def test_publication_refuses_redirected_storage_entries_without_traversing_them(
    store, source, result, encoder, monkeypatch, name,
):
    out = store / "out"
    out.mkdir(parents=True)
    (store / "scratch").mkdir()
    (out / VIDEO).write_bytes(b"untouched movie")
    (out / ARCHIVE).write_bytes(b"untouched archive")
    target = store / name
    info = target.lstat()
    redirect = SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    lstat = Path.lstat
    monkeypatch.setattr(Path, "lstat", lambda p: redirect if p == target else lstat(p))
    monkeypatch.setattr(encoder, "encode_processed_video", lambda *_: pytest.fail("invalid storage admitted"))
    if name != "scratch":
        listed = artifacts.list_media_artifacts()
        assert listed == ([p for p in (out / ARCHIVE, out / VIDEO) if p != target] if target.parent == out else [])
    with pytest.raises(ValueError, match="ordinary"):
        artifacts.publish_video_artifacts(source, result, source.name)
    assert (out / VIDEO).read_bytes() == b"untouched movie"
    assert (out / ARCHIVE).read_bytes() == b"untouched archive"
    assert not list((store / "scratch").iterdir())


def test_concurrent_publication_keeps_prior_pair_visible_during_staging(store, source, result, encoder, monkeypatch):
    video, archive = artifacts.publish_video_artifacts(source, result, "original.avi")
    second_source = source.with_name("another.avi")
    second_source.write_bytes(b"another clip")
    started, release, second_requested = Event(), Event(), Event()
    calls = []
    encode = encoder.encode_processed_video

    def pause_first(path, destination, run):
        calls.append(path)
        if path == source:
            started.set()
            assert release.wait(timeout=10)
        encode(path, destination, run)

    def submit_second():
        second_requested.set()
        return artifacts.publish_video_artifacts(second_source, deepcopy(result), second_source.name)

    monkeypatch.setattr(encoder, "encode_processed_video", pause_first)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(artifacts.publish_video_artifacts, source, result, "first.avi")
        try:
            assert started.wait(timeout=10)
            second = pool.submit(submit_second)
            assert second_requested.wait(timeout=10)
            assert pool.submit(artifacts.list_media_artifacts).result(timeout=5) == [archive, video]
            with zipfile.ZipFile(archive) as bundle:
                assert json.loads(bundle.read(MANIFEST))["source_name"] == "original.avi"
            assert calls == [source]
        finally:
            release.set()
        assert first.result(timeout=10) == second.result(timeout=10) == (video, archive)
    assert calls == [source, second_source] and video.read_bytes() == b"fixture movie: another clip"
    with zipfile.ZipFile(archive) as bundle:
        assert json.loads(bundle.read(MANIFEST))["source_name"] == second_source.name
    assert not list((store / "scratch").iterdir())


def test_snapshot_waits_for_a_failed_pair_swap_to_roll_back(source, result, encoder, monkeypatch):
    video, archive = artifacts.publish_video_artifacts(source, result, "previous.avi")
    old = artifacts.media_snapshots()
    second_replace, requested, release = Event(), Event(), Event()
    replace = os.replace

    def deny_second(staged, destination):
        if destination == archive:
            second_replace.set()
            assert release.wait(timeout=10)
            raise PermissionError("ZIP busy")
        return replace(staged, destination)

    def snapshot():
        requested.set()
        return artifacts.media_snapshots()

    monkeypatch.setattr(os, "replace", deny_second)
    with ThreadPoolExecutor(max_workers=2) as pool:
        publish = pool.submit(artifacts.publish_video_artifacts, source, result, "new.avi")
        try:
            assert second_replace.wait(timeout=10)
            assert artifacts.file_signature(video.lstat()) != old[video]
            listing = pool.submit(snapshot)
            assert requested.wait(timeout=10)
            with pytest.raises(TimeoutError):
                listing.result(timeout=0.1)
        finally:
            release.set()
        with pytest.raises(PermissionError, match="ZIP busy"):
            publish.result(timeout=10)
        assert listing.result(timeout=10) == old
