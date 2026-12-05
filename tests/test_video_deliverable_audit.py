from contextlib import nullcontext
import re

import av
import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import FileResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from utils.verify_video_deliverable import _check_http, _inspect_media


def _write_clip(path, *, size=(1920, 1080), video_codec="libx264", audio_codec="aac",
                container="mp4", pixel_format="yuv420p", interlaced=False):
    with av.open(str(path), "w", format=container) as output:
        video = output.add_stream(video_codec, rate=25)
        video.width, video.height = size
        video.pix_fmt = pixel_format
        video.codec_context.thread_count = 1
        if interlaced:
            video.options = {"x264-params": "tff=1"}
        if audio_codec:
            audio = output.add_stream(audio_codec, rate=48_000)
            audio.layout = "mono"

        frame = av.VideoFrame(*size, format=pixel_format)
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        output.mux(video.encode(frame))
        output.mux(video.encode())
        if audio_codec:
            samples = av.AudioFrame(format=audio.format.name, layout="mono", samples=1920)
            samples.sample_rate = 48_000
            samples.planes[0].update(bytes(samples.planes[0].buffer_size))
            output.mux(audio.encode(samples))
            output.mux(audio.encode())
    return path


def test_inspect_progressive_mp4(tmp_path):
    summary = _inspect_media(_write_clip(tmp_path / "clip.mp4")).lower().replace(".", "")
    assert all(token in summary for token in ("1920", "1080", "h264", "aac"))


@pytest.mark.parametrize("content", [None, b"", b"not a movie"], ids=["missing", "empty", "corrupt"])
def test_inspect_unreadable_media(tmp_path, content):
    path = tmp_path / "clip.mp4"
    if content is None:
        _write_clip(tmp_path / "other.mp4")  # An adjacent valid MP4 is not a substitute.
    else:
        path.write_bytes(content)
    with pytest.raises((OSError, ValueError)):
        _inspect_media(path)


@pytest.mark.parametrize("options", [
    pytest.param({"size": (1280, 1080)}, id="width"),
    pytest.param({"size": (1920, 720)}, id="height"),
    pytest.param({"video_codec": "mpeg4"}, id="not-h264"),
    pytest.param({"audio_codec": None}, id="no-audio"),
    pytest.param({"audio_codec": "alac"}, id="not-aac"),
    pytest.param({"interlaced": True}, id="interlaced"),
    pytest.param({"pixel_format": "yuv444p"}, id="wrong-chroma"),
    pytest.param({"container": "matroska"}, id="matroska-as-mp4"),
    pytest.param({"container": "mov"}, id="quicktime-as-mp4"),
])
def test_inspect_wrong_profile(tmp_path, options):
    path = _write_clip(tmp_path / "clip.mp4", **options)
    with pytest.raises((OSError, ValueError)):
        _inspect_media(path)


@pytest.mark.parametrize("track", ["video", "audio"])
def test_inspect_corrupt_packets(tmp_path, track):
    path = _write_clip(tmp_path / "clip.mp4")
    with av.open(str(path)) as source:
        spans = [(p.pos, p.size) for p in source.demux(**{track: 0}) if p.size]
    assert spans
    with path.open("r+b") as target:
        for offset, length in spans:  # Keep valid MP4 headers and track declarations.
            target.seek(offset)
            target.write(bytes(length))
    with pytest.raises((OSError, ValueError)):
        _inspect_media(path)


@pytest.fixture
def file_origin(tmp_path):
    path = tmp_path / "clip.mp4"
    gets = []

    async def serve(request):
        if request.method == "GET":
            gets.append(request.headers.get("range"))
        return FileResponse(path, media_type="video/mp4")

    with TestClient(Starlette(routes=[Route("/clip", serve)])) as client:
        yield path, client, gets


def test_http_file_response(file_origin):
    path, client, gets = file_origin
    _write_clip(path)
    summary = _check_http(client, "/clip", path)
    assert isinstance(summary, str) and summary.strip()
    assert gets.count(None) == 1
    selection, = (value for value in gets if value is not None)
    match = re.fullmatch(r"bytes=(\d+)-\d*", selection, re.IGNORECASE)
    assert match and 0 < int(match[1]) < path.stat().st_size


@pytest.mark.parametrize("fault", ["ignored-range", "bad-range-header", "wrong-range-total", "wrong-range-mime",
                                   "wrong-range-bytes", "long-range", "wrong-full-tail", "short-full"])
def test_http_rejects_faulty_transfer(file_origin, fault):
    path, origin, _ = file_origin
    path.write_bytes(b"header" + bytes(range(251)) * 1024)  # Tail is past the first 64 KiB.

    def transfer(request):
        headers = dict(request.headers)
        if fault == "ignored-range":
            headers.pop("range", None)
        original = origin.request(request.method, request.url.path, headers=headers)
        headers, body = dict(original.headers), original.content
        if original.status_code == 206:
            if fault == "bad-range-header":
                headers["content-range"] = "not a byte range"
            elif fault == "wrong-range-total":
                span = headers["content-range"].partition("/")[0]
                headers["content-range"] = f"{span}/{path.stat().st_size + 1}"
            elif fault == "wrong-range-mime":
                headers["content-type"] = "application/octet-stream"
            elif fault == "wrong-range-bytes":
                body = bytes([body[0] ^ 1]) + body[1:]
            elif fault == "long-range":
                body += b"x"
        elif fault == "wrong-full-tail":
            body = body[:-1] + bytes([body[-1] ^ 1])
        elif fault == "short-full":
            body = body[:-1]
        headers["content-length"] = str(len(body))
        return httpx.Response(original.status_code, headers=headers, content=body)

    with httpx.Client(transport=httpx.MockTransport(transfer)) as client, pytest.raises(ValueError):
        _check_http(client, "http://audit.test/clip", path)


def test_audit_requires_the_exact_rendered_asset(file_origin, monkeypatch, capsys):
    import streamlit as st
    from ui.tabs_video import tab_video_export
    from utils import verify_video_deliverable as audit

    path, origin, _ = file_origin
    _write_clip(path)

    def control_player(*_):
        with path.open("rb") as source:
            st.video(source)

    monkeypatch.setattr(audit, "TARGET_VIDEO", path)
    monkeypatch.setattr(audit.httpx, "Client", lambda **_: nullcontext(origin))
    monkeypatch.setattr(tab_video_export, "render_tab_video_export", control_player)
    assert audit.verify_video_artifact("/clip")
    assert "[PASS] Streamlit" in capsys.readouterr().out

    monkeypatch.setattr(tab_video_export, "render_tab_video_export", lambda *_: st.video(b"unrelated video"))
    assert not audit.verify_video_artifact("/clip")
    assert "[FAIL] Streamlit" in capsys.readouterr().out


def test_missing_file_requires_a_relevant_banner(tmp_path, monkeypatch):
    import streamlit as st
    from ui.tabs_video import tab_video_export
    from utils.verify_video_deliverable import _check_ui

    missing = tmp_path / "absent.mp4"
    monkeypatch.setattr(tab_video_export, "render_tab_video_export", lambda *_: st.warning("Partial sampling"))
    with pytest.raises(ValueError, match="no missing-video"):
        _check_ui(missing)
    monkeypatch.setattr(tab_video_export, "render_tab_video_export", lambda *_: st.warning("Processed video not found"))
    assert "Missing-file warning rendered" in _check_ui(missing)
