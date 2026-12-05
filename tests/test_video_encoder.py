"""Decode real, short-lived inputs and outputs; never use the publication directory."""

from fractions import Fraction
import io

import av
import cv2
import numpy as np
import pytest

from modules.video import (apply_temporal_color_balance, detect_scenes, open_video_source,
                           process_video_pipeline)
from modules.video import video_encoder as encoder


_CLOCK = Fraction(1, 30_000)
_NTSC = Fraction(30_000, 1001)


def _source(path, *, ticks=(0, 1001, 2002, 3003, 4004, 5005), last=1001, size=(96, 64),
            audio_start=None, gap=0, interlaced=False, rotation=0, sar=Fraction(1)):
    """Time is explicit on both tracks, including the final frame's duration."""
    matroska = path.suffix == ".mkv"
    options = {} if matroska else {"movflags": "+faststart", "movie_timescale": "720000"}
    with av.open(str(path), "w", options=options) as out:
        video = out.add_stream("libx264", rate=_NTSC)
        video.width, video.height = size
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 1
        video.time_base = video.codec_context.time_base = _CLOCK
        video.codec_context.sample_aspect_ratio = sar
        video.codec_context.flags |= av.codec.context.Flags.frame_duration
        video.options = {"crf": "12", "preset": "veryfast", "tune": "zerolatency"}
        if matroska:
            video.options = {"crf": "12", "x264-params": "bframes=2:b-adapt=0:scenecut=0"}
        elif interlaced:
            video.options = {**video.options, "x264-params": "tff=1"}
        if rotation:
            video.set_display_rotation(rotation)
        if audio_start is not None:
            audio = out.add_stream("aac" if path.suffix == ".mp4" else "pcm_s16le", rate=44_100)
            audio.layout, audio.codec_context.thread_count = "stereo", 1

        colors = [(40, 74, 110), (65, 85, 115), (50, 70, 140), (160, 100, 46), (170, 85, 32), (175, 75, 40)]
        for i, (pts, stop) in enumerate(zip(ticks, (*ticks[1:], ticks[-1] + last), strict=True)):
            image = np.full((size[1], size[0], 3), colors[i % len(colors)], np.uint8)
            image[:, :size[0] // 4] = (57 + i * 12, 122, 177 - i * 15)
            image[4:16, 6 + 4 * i:18 + 4 * i] = (82 + i * 9, 107, 135 - i * 4)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base, frame.duration = pts, _CLOCK, stop - pts
            out.mux(video.encode(frame))
        out.mux(video.encode())
        if audio_start is not None:
            t = np.arange(6615) / 44_100  # 150 ms of two identifiable tones.
            stereo = np.array([np.sin(2 * np.pi * 600 * t), np.cos(2 * np.pi * 1200 * t)], dtype=np.float32) * 0.35
            for samples, offset in ((stereo[:, :2205], 0), (stereo[:, 2205:], 2205 + gap)):
                sound = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples), format="fltp", layout="stereo")
                sound.pts, sound.time_base, sound.sample_rate = audio_start + offset, Fraction(1, 44_100), 44_100
                out.mux(audio.encode(sound))
            out.mux(audio.encode())
    return path


def _analyze(source, **options):
    result = process_video_pipeline(source, sample_every_n_frames=2, max_keyframes=2, **options)
    assert result.module_result.metrics.get("sampling_stop_reason") in ("end_of_stream", "max_keyframes"), result
    return result


@pytest.mark.parametrize("threshold", [-1.0, 0.91])
def test_real_grade_every_frame_vfr_and_seekable_mp4(tmp_path, threshold):
    ticks = (0, 1001, 1501, 4004, 5005, 7007)
    source = _source(tmp_path / "graded.mp4", ticks=ticks, last=2002)
    grade = dict(apply_grading=True, lift=[0.07, -0.04, 0.11], gamma=[0.72, 1.21, 1.05],
                 gain=[0.7, 0.85, 0.75], saturation=0.74, preset="Custom")
    result = _analyze(source, scene_cut_threshold=threshold, ema_alpha=0.29, white_balance_method="max_rgb", **grade)
    assert result.status.value == "partial" and len(result.transformed_frames) == 2
    with av.open(str(source)) as media:
        raw = [f.to_ndarray(format="bgr24") for f in media.decode(video=0)]
    cuts = detect_scenes(raw, correlation_threshold=threshold)["scene_cut_indices"]
    if threshold > 0:
        assert any(i not in (0, 2) for i in cuts)  # Transitions the preview never sampled.
    else:
        assert not cuts
    expected = apply_temporal_color_balance(raw, scene_cut_indices=cuts, alpha=0.29, method="max_rgb", **grade)["frames"]
    other_cuts = [] if cuts else detect_scenes(raw, correlation_threshold=0.91)["scene_cut_indices"]
    wrong = apply_temporal_color_balance(raw, scene_cut_indices=other_cuts, alpha=0.29, method="max_rgb", **grade)["frames"]
    # Some transitions must actually distinguish the chosen threshold from its opposite.
    assert max(np.abs(a.astype(int) - b).mean() for a, b in zip(expected, wrong, strict=True)) > 6
    destination = tmp_path / "staged.mp4"
    encoder.encode_processed_video(source, destination, result)
    binary = destination.read_bytes()
    assert binary.index(b"moov") < binary.index(b"mdat") and b"moof" not in binary
    with av.open(str(destination)) as media:
        video, audio = media.streams.video[0], media.streams.audio[0]
        assert (video.codec_context.name, video.width, video.height, video.pix_fmt) == ("h264", 1920, 1080, "yuv420p")
        assert (audio.codec_context.name, audio.rate) == ("aac", 48_000)
        assert video.duration * video.time_base == (ticks[-1] + 2002) * _CLOCK
        assert video.frames == len(ticks)
        for i, (frame, original, wanted) in enumerate(zip(media.decode(video), raw, expected, strict=True)):
            assert frame.pts * frame.time_base == ticks[i] * _CLOCK and not frame.interlaced_frame
            image = frame.to_ndarray(format="bgr24")
            # Native 3:2 image fills a 1620x1080 rectangle between two 150px pillars.
            assert image[:, :144].max() <= 3 and image[:, -144:].max() <= 3
            small = cv2.resize(image[:, 150:1770], (96, 64), interpolation=cv2.INTER_AREA)
            error = np.abs(small.astype(int) - wanted).mean()
            assert error < 5  # Two limited-range color conversions plus lossy 4:2:0 encoding.
            if np.abs(wanted.astype(int) - wrong[i]).mean() > 6:
                assert error + 2 < np.abs(small.astype(int) - wrong[i]).mean()
            assert np.abs(small.astype(int) - original).mean() > 12
        media.seek(0, stream=video)
        assert next(media.decode(video)).pts == 0


def test_ntsc_silent_upload_preserves_cursor_and_fractional_end(tmp_path, monkeypatch):
    source = _source(tmp_path / "original.mp4", size=(128, 48))
    payload = io.BytesIO(source.read_bytes())
    payload.seek(11)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    destination = tmp_path / "staged.mp4"
    destination.touch()  # An empty staging file is valid too.
    with open_video_source({"source": payload, "filename": "original.mp4"}) as (staged, _):
        encoder.encode_processed_video(staged, destination, _analyze(staged))
    assert not staged.exists() and payload.tell() == 11
    end = 6 / _NTSC
    with av.open(str(destination)) as media:
        video, audio = media.streams.video[0], media.streams.audio[0]
        assert video.average_rate == _NTSC and video.duration * video.time_base == end
        assert audio.start_time == 0 and audio.duration == round(end * audio.rate)
        frames = list(media.decode(video))
        assert [f.pts * f.time_base for f in frames] == [i / _NTSC for i in range(6)]
        pic = frames[0].to_ndarray(format="bgr24")
        assert pic[:174].max() <= 3 and pic[-174:].max() <= 3  # 128:48 letterboxed, never stretched.
        assert pic[188:894, 20:-20].mean() > 40
    with av.open(str(destination)) as media:
        pcm = np.concatenate([f.to_ndarray() for f in media.decode(audio=0)], axis=1)
        assert pcm.shape[1] >= round(end * 48_000) and np.abs(pcm).max() < 1e-5


@pytest.mark.parametrize("suffix,video_offset,audio_start", [(".mov", 0, 2205), (".mp4", 1500, 0)])
def test_real_stereo_audio_resampled_without_losing_offset_or_tail(tmp_path, suffix, video_offset, audio_start):
    ticks = tuple(video_offset + 1001 * i for i in range(4))
    source = _source(tmp_path / ("sound" + suffix), ticks=ticks, audio_start=audio_start)
    destination = tmp_path / "staged.mp4"
    encoder.encode_processed_video(source, destination, _analyze(source))
    origin = min(video_offset * _CLOCK, Fraction(audio_start, 44_100))
    with av.open(str(destination)) as media:
        video, audio = media.streams.video[0], media.streams.audio[0]
        assert [f.pts * f.time_base for f in media.decode(video)] == [tick * _CLOCK - origin for tick in ticks]
        assert video.duration * video.time_base == 4 / _NTSC
        assert audio.codec_context.name == "aac" and audio.rate == 48_000 and audio.channels == 2
        expected_end = Fraction(audio_start + 6615, 44_100) - origin
        assert abs(audio.duration * audio.time_base - expected_end) <= Fraction(1, audio.rate)
    with av.open(str(destination)) as media:
        pcm = np.concatenate([f.to_ndarray() for f in media.decode(audio=0)], axis=1)
    onset = round((Fraction(audio_start, 44_100) - origin) * 48_000)
    if onset:
        assert np.abs(pcm[:, :onset - 512]).max() < 0.01
    wave = pcm[:, onset + 960:onset + 5760]
    assert wave.shape == (2, 4800) and np.min(wave.std(axis=1)) > 0.18
    for channel, hz in zip(wave, (600, 1200), strict=True):
        assert np.abs(np.fft.rfft(channel)).argmax() * 10 == hz


def test_reordered_video_and_internal_audio_gap_on_matroska_clock(tmp_path):
    source = _source(tmp_path / "gap.mkv", audio_start=0, gap=2205)
    with av.open(str(source)) as media:
        assert media.streams.video[0].has_b_frames and media.streams.audio[0].time_base == Fraction(1, 1000)
        pts = [f.pts * f.time_base for f in media.decode(video=0)]
    destination = tmp_path / "staged.mp4"
    encoder.encode_processed_video(source, destination, _analyze(source))
    with av.open(str(destination)) as media:
        assert [f.pts * f.time_base for f in media.decode(video=0)] == pts
    with av.open(str(destination)) as media:
        pcm = np.concatenate([f.to_ndarray() for f in media.decode(audio=0)], axis=1)
    assert pcm[:, 480:1920].std() > 0.18
    assert np.abs(pcm[:, 2880:4320]).max() < 0.01  # 60..90 ms lies inside the source's 50..100 ms gap.
    assert pcm[:, 5280:9000].std() > 0.18


def test_anamorphic_rotated_interlaced_source(tmp_path):
    source = _source(tmp_path / "rotated.mp4", rotation=90, sar=Fraction(2), interlaced=True)
    with av.open(str(source)) as media:
        f = next(media.decode(video=0))
        assert f.interlaced_frame and f.rotation == 90
        assert media.streams.video[0].sample_aspect_ratio == 2
    destination = tmp_path / "progressive.mp4"
    encoder.encode_processed_video(source, destination, _analyze(source))
    with av.open(str(destination)) as media:
        frames = list(media.decode(video=0))
        assert len(frames) == 6 and all(not f.interlaced_frame and not f.rotation for f in frames)
        assert [f.pts * f.time_base for f in frames] == [i / _NTSC for i in range(6)]
        image = frames[0].to_ndarray(format="bgr24")
        assert image[:, :775].max() < 4 and image[:, 1145:].max() < 4
        assert image[:, 790:1130].mean() > 40  # 3:1 display rotated to 1:3, 360px active width.


def test_output_limits_and_invalid_result_do_not_leave_media(tmp_path, monkeypatch):
    source = _source(tmp_path / "source.mp4")
    result = _analyze(source)
    destination = tmp_path / "staged.mp4"
    with pytest.raises(ValueError, match="staging"):
        encoder.encode_processed_video(source, source, result)
    monkeypatch.setattr(encoder, "_MAX_OUTPUT_BYTES", 100)
    with pytest.raises(ValueError, match="output size"):
        encoder.encode_processed_video(source, destination, result)
    assert not destination.exists()
    with monkeypatch.context() as limit:
        limit.setattr(encoder, "_MAX_FRAMES", 3)
        with pytest.raises(ValueError, match="frame.*limit"):
            encoder.encode_processed_video(source, destination, result)
    result.module_result.metrics.pop("gamma")
    with pytest.raises(ValueError, match="Missing pipeline"):
        encoder.encode_processed_video(source, destination, result)
    result.module_result.metrics["sampling_stop_reason"] = "early_end_of_stream"
    with pytest.raises(ValueError, match="readable source"):
        encoder.encode_processed_video(source, destination, result)
    assert not destination.exists()


def test_streaming_ema_does_not_accumulate_diagnostics():
    streaming = encoder.TemporalColorStabilizer(record_history=False)
    reference = encoder.TemporalColorStabilizer()
    for i in range(40):
        frame = np.full((4, 4, 3), (20 + i, 60, 160 - i), dtype=np.uint8)
        np.testing.assert_array_equal(streaming.step(frame), reference.step(frame))
        assert not streaming.gain_history
    assert len(reference.gain_history) == 40


def test_declared_track_truncated_after_analysis_is_an_error(tmp_path):
    source = _source(tmp_path / "truncated.mp4")
    result = _analyze(source)
    with av.open(str(source)) as media:
        offsets = [p.pos for p in media.demux(video=0) if p.size]
    with source.open("r+b") as handle:
        handle.truncate(offsets[-1])  # Valid moov and five still-decodable frames, missing sixth sample.
    destination = tmp_path / "staged.mp4"
    with pytest.raises((ValueError, av.FFmpegError)):
        encoder.encode_processed_video(source, destination, result)
    assert not destination.exists()


def test_corrupt_real_audio_is_not_replaced_with_silence(tmp_path):
    source = _source(tmp_path / "damaged.mp4", audio_start=0)
    result = _analyze(source)
    with av.open(str(source)) as media:
        spans = [(p.pos, p.size) for p in media.demux(audio=0) if p.size]
    with source.open("r+b") as file:
        for offset, size in spans:
            file.seek(offset)
            file.write(bytes(size))
    destination = tmp_path / "staged.mp4"
    with pytest.raises((ValueError, av.FFmpegError)):
        encoder.encode_processed_video(source, destination, result)
    assert not destination.exists()
