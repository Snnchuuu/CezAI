"""Plate normalization, EasyOCR results and vote regressions."""

from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from cezai.vision.plate_reader import PlateReader, normalize_plate


@pytest.mark.parametrize("raw", [
    "L SH 4775", "LSH4775", "TRLSH4775", "L5H4775", "I5H4775", "1SH4775",
    "S4ABC123", "3SABC123", "B1ABC123", "1IABC123", "AB123CD", "34AB12S",
    "06ABC12O", "35AB123T", "B34AB123", "D34AB123", "F06ABC123", "I34AB123",
    "06A8B123",  # Two equally cheap, different valid layouts: leave ambiguous.
])
def test_foreign_or_ambiguous_repairs_are_not_manufactured_into_turkish_plates(raw):
    assert normalize_plate(raw) is None


@pytest.mark.parametrize("province", range(1, 82))
def test_literal_valid_provinces_and_all_supported_layouts_are_preserved(province):
    for body in ("A1234", "AB123", "ABC12"):
        raw = f"{province:02}{body}"
        assert normalize_plate(raw).replace(" ", "") == raw


@pytest.mark.parametrize("raw,expected", [
    ("O6 A8C 1Z3", "06 ABC 123"), ("06 AB 1O5", "06 AB 105"),
    ("TR 06 ABC 123", "06 ABC 123"), ("T34AB123", "34 AB 123"),
    ("D6PJ213", "06 PJ 213"),
])
def test_supported_unambiguous_repairs_remain_available(raw, expected):
    assert normalize_plate(raw) == expected


def reader_without_models(text="06 ABC 123", confidence=.95):
    reader = PlateReader.__new__(PlateReader)
    reader.ocr = Mock()
    reader.ocr.readtext.return_value = [([[0, 0]], text, confidence)]
    reader.min_ocr_confidence = .3
    reader.read_every_n_frames, reader.max_reads_per_track, reader.min_votes = 5, 8, 2
    reader.smart_scheduling = False
    reader._votes, reader._attempts, reader._last_frame, reader._schedules = {}, {}, {}, {}
    image = np.zeros((20, 80, 3), np.uint8)
    reader.read = lambda frame, bbox: reader.read_text(image)
    return reader


@pytest.mark.parametrize("text", ["L SH 4775", "L5H4775", "1SH4775", "34AB12S"])
def test_two_consistent_foreign_readings_cannot_confirm_a_repaired_plate(text):
    reader = reader_without_models(text)
    for frame in (0, 5):
        assert reader.update(7, None, (0, 0, 10, 10), frame) is None
    assert not reader.is_confirmed(7)
    assert not reader._votes


def test_two_separate_frames_are_still_required_for_valid_native_plate():
    reader = reader_without_models()
    reader.update(7, None, (0, 0, 10, 10), 0)
    reader.update(7, None, (0, 0, 10, 10), 0)
    assert not reader.is_confirmed(7)
    reader.update(7, None, (0, 0, 10, 10), 5)
    assert reader.is_confirmed(7)
    assert reader._votes[7] == Counter({"06 ABC 123": 2})


@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), -1, 1.1, .29])
def test_invalid_or_low_native_confidence_never_supplies_a_vote(confidence):
    reader = reader_without_models(confidence=confidence)
    for frame in (0, 5):
        reader.update(7, None, (0, 0, 10, 10), frame)
    assert not reader.get_plate(7)


def test_easyocr_reader_is_loaded_once_without_download(monkeypatch):
    import easyocr
    import ultralytics
    model = Mock()
    monkeypatch.setattr(ultralytics, "YOLO", Mock(return_value=model))
    factory = Mock(return_value=Mock())
    monkeypatch.setattr(easyocr, "Reader", factory)
    default = PlateReader(device="cpu")
    assert default.ocr is factory.return_value
    assert factory.call_args.args == (["en"],)
    assert factory.call_args.kwargs["gpu"] is False
    assert factory.call_args.kwargs["download_enabled"] is False
    assert factory.call_count == 1


def test_easyocr_retains_segment_order_and_confidence_mean():
    backend = Mock()
    backend.readtext.return_value = [([[20, 0]], "ABC123", .9), ([[0, 0]], "06", .7)]
    reader = reader_without_models()
    reader.ocr = backend
    reading = reader.read_text(np.zeros((20, 80, 3), np.uint8))
    assert reading.raw_text == "06ABC123"
    assert reading.confidence == pytest.approx(.8)
    assert reading.text == "06 ABC 123"
    assert backend.readtext.call_args.kwargs == {
        "allowlist": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", "detail": 1}


def test_pipeline_resets_plates_and_releases_reader_even_if_both_fail():
    from test_pipeline import session, track
    reader = reader_without_models()
    reader.reset = Mock(side_effect=[None, RuntimeError("OCR cleanup failed")])
    pipeline, video, tracker, *_ = session([[track()]], plate_reader_factory=lambda: reader)
    error = ValueError("tracking failed")
    tracker.track.side_effect = error
    video.cleanup_error = OSError("video cleanup failed")
    with pytest.raises(ValueError) as raised:
        list(pipeline.run())
    assert raised.value is error
    assert video.released == 1
    assert any("OCR cleanup failed" in note for note in error.__notes__)
    assert any("video cleanup failed" in note for note in error.__notes__)
