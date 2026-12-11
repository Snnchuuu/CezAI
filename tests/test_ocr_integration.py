"""Country-repair regressions and isolated, bounded OCR strategy lifecycle."""

from collections import Counter
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from cezai.vision.ocr_strategies import (
    IOCRStrategy, EasyOCRStrategy, OCRReading, OCRBackendError, PaddleOCRStrategy,
)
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


class StubStrategy(IOCRStrategy):
    def __init__(self, text="06 ABC 123", confidence=.95):
        self.text, self.confidence, self.closed = text, confidence, 0

    def read(self, crop):
        return OCRReading(self.text, self.confidence, 1)

    def close(self):
        self.closed += 1


def reader_without_models(strategy):
    reader = PlateReader.__new__(PlateReader)
    reader.ocr_strategy = strategy
    reader.min_ocr_confidence = .3
    reader.read_every_n_frames, reader.max_reads_per_track, reader.min_votes = 5, 8, 2
    reader.smart_scheduling = False
    reader._votes, reader._attempts, reader._last_frame, reader._schedules = {}, {}, {}, {}
    image = np.zeros((20, 80, 3), np.uint8)
    reader.read = lambda frame, bbox: reader.read_text(image)
    return reader


@pytest.mark.parametrize("text", ["L SH 4775", "L5H4775", "1SH4775", "34AB12S"])
def test_two_consistent_foreign_readings_cannot_confirm_a_repaired_plate(text):
    reader = reader_without_models(StubStrategy(text))
    for frame in (0, 5):
        assert reader.update(7, None, (0, 0, 10, 10), frame) is None
    assert not reader.is_confirmed(7)
    assert not reader._votes


def test_two_separate_frames_are_still_required_for_valid_native_plate():
    reader = reader_without_models(StubStrategy())
    reader.update(7, None, (0, 0, 10, 10), 0)
    reader.update(7, None, (0, 0, 10, 10), 0)
    assert not reader.is_confirmed(7)
    reader.update(7, None, (0, 0, 10, 10), 5)
    assert reader.is_confirmed(7)
    assert reader._votes[7] == Counter({"06 ABC 123": 2})


@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), -1, 1.1, .29])
def test_invalid_or_low_native_confidence_never_supplies_a_vote(confidence):
    reader = reader_without_models(StubStrategy(confidence=confidence))
    for frame in (0, 5):
        reader.update(7, None, (0, 0, 10, 10), frame)
    assert not reader.get_plate(7)


def test_strategy_selection_keeps_easy_default_and_can_inject_without_loading_easy(monkeypatch):
    import easyocr
    import ultralytics
    model = Mock()
    monkeypatch.setattr(ultralytics, "YOLO", Mock(return_value=model))
    factory = Mock(return_value=Mock())
    monkeypatch.setattr(easyocr, "Reader", factory)
    default = PlateReader(device="cpu")
    assert isinstance(default.ocr_strategy, EasyOCRStrategy)
    assert factory.call_args.kwargs["download_enabled"] is False
    strategy = StubStrategy()
    selected = PlateReader(device="cpu", ocr_strategy=strategy)
    assert selected.ocr_strategy is strategy
    assert factory.call_count == 1
    selected.close()
    assert strategy.closed == 1


def test_easy_strategy_retains_segment_order_and_confidence_mean():
    backend = Mock()
    backend.readtext.return_value = [([[20, 0]], "ABC123", .9), ([[0, 0]], "06", .7)]
    strategy = EasyOCRStrategy(reader=backend)
    reading = strategy.read(np.zeros((20, 80, 3), np.uint8))
    assert reading.raw_text == "06ABC123"
    assert reading.confidence == pytest.approx(.8)
    assert reading.segments == 2


@pytest.fixture
def fake_paddle_files(tmp_path, monkeypatch):
    import cezai.vision.ocr_strategies as module
    model = tmp_path / "model"
    model.mkdir()
    for name in ("inference.yml", "inference.json", "inference.pdiparams"):
        (model / name).write_bytes(b"test model placeholder")
    worker = tmp_path / "worker.py"
    monkeypatch.setattr(module, "_WORKER_SCRIPT", worker)
    return model, worker


def make_worker(path, response=None, delay_start=False, delay_read=False):
    response = response or "{'kind':'reading','id':r['id'],'text':'06ABC123','confidence':.9}"
    path.write_text(
        "import json,sys,os,time\n"
        + ("time.sleep(5)\n" if delay_start else "")
        + "print('CEZAI_OCR:'+json.dumps({'kind':'ready','pid':os.getpid(),'pythonpath':os.getenv('PYTHONPATH')}),flush=True)\n"
        + "for line in sys.stdin:\n"
        + " r=json.loads(line)\n"
        + " if r.get('stop'):break\n"
        + (" time.sleep(5)\n" if delay_read else "")
        + " print('CEZAI_OCR:'+json.dumps(" + response + "),flush=True)\n", encoding="utf8")


def test_worker_roundtrip_is_isolated_and_close_is_idempotent(fake_paddle_files, monkeypatch):
    model, worker = fake_paddle_files
    make_worker(worker)
    monkeypatch.setenv("PYTHONPATH", "must-not-leak-to-worker")
    backend = PaddleOCRStrategy(worker_python=sys.executable, model_directory=model)
    assert backend.metadata["pythonpath"] is None
    assert backend.read(np.zeros((14, 56, 3), np.uint8)).raw_text == "06ABC123"
    backend.close()
    backend.close()
    assert backend._process.poll() is not None
    import psutil
    assert not psutil.pid_exists(backend.worker_pid)
    with pytest.raises(OCRBackendError, match="closed"):
        backend.read(np.zeros((14, 56, 3), np.uint8))


@pytest.mark.parametrize("response", [
    "{'kind':'reading','id':r['id']+1,'text':'06ABC123','confidence':.9}",
    "{'error':'native backend failed'}",
    "{'kind':'reading','id':r['id'],'text':'06ABC123','confidence':float('nan')}",
])
def test_failed_or_mismatched_worker_reading_is_not_reused(fake_paddle_files, response):
    model, worker = fake_paddle_files
    make_worker(worker, response=response)
    backend = PaddleOCRStrategy(worker_python=sys.executable, model_directory=model)
    with pytest.raises(OCRBackendError):
        backend.read(np.zeros((14, 56, 3), np.uint8))
    assert backend._process.poll() is not None
    import psutil
    assert not psutil.pid_exists(backend.worker_pid)


def test_worker_startup_timeout_does_not_leave_a_process(fake_paddle_files):
    model, worker = fake_paddle_files
    make_worker(worker, delay_start=True)
    with pytest.raises(OCRBackendError, match="timed out"):
        PaddleOCRStrategy(worker_python=sys.executable, model_directory=model, startup_timeout=.05)


def test_worker_read_timeout_closes_backend(fake_paddle_files):
    model, worker = fake_paddle_files
    make_worker(worker, delay_read=True)
    backend = PaddleOCRStrategy(worker_python=sys.executable, model_directory=model, read_timeout=.05)
    with pytest.raises(OCRBackendError, match="timed out"):
        backend.read(np.zeros((14, 56, 3), np.uint8))
    assert backend._process.poll() is not None
    import psutil
    assert not psutil.pid_exists(backend.worker_pid)


def test_missing_model_fails_before_worker_or_download(monkeypatch, tmp_path):
    import cezai.vision.ocr_strategies as module
    launch = Mock()
    monkeypatch.setattr(module.subprocess, "Popen", launch)
    with pytest.raises(OCRBackendError, match="model file missing"):
        PaddleOCRStrategy(worker_python=sys.executable, model_directory=tmp_path)
    launch.assert_not_called()


def test_pipeline_closes_backend_and_reader_even_if_both_fail():
    from test_pipeline import session, track
    strategy = StubStrategy()
    strategy.close = Mock(side_effect=RuntimeError("OCR cleanup failed"))
    reader = reader_without_models(strategy)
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
